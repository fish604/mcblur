//
//  MCMotionBlur - iOS 动态模糊（Motion Blur）注入 dylib
//  原理：Hook CAMetalLayer 的 drawable 呈现时机，在 App 自己的 command buffer 末尾
//        追加一个 compute pass，把"当前帧"和"上一帧(历史缓冲)"做指数混合，
//        产生拖影/动态模糊，然后把结果回写进 drawable 纹理并更新历史缓冲。
//
//  编译：见 README.md（GitHub Actions 云编译，无需 Mac）
//  注入：用轻松签/全能签等自签工具把本 dylib 注入 IPA 后重签安装
//

#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <UIKit/UIKit.h>
#import <string.h>
#import <stdlib.h>
#import <dispatch/dispatch.h>

// ======== 可调参数 ========
// 0.0 = 关闭；越大拖影越长越糊。0.30~0.45 比较自然。
static float kBlurAmount = 0.35f;
// ==========================

#define MBLOG(fmt, ...) NSLog(@"[MCBlur] " fmt, ##__VA_ARGS__)

static NSString *const kBlurShaderSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void mb_blend(texture2d<float, access::read>  cur  [[texture(0)]],\n"
     "                     texture2d<float, access::read>  hist [[texture(1)]],\n"
     "                     texture2d<float, access::write> dst  [[texture(2)]],\n"
     "                     constant float &k [[buffer(0)]],\n"
     "                     uint2 gid [[thread_position_in_grid]])\n"
     "{\n"
     "    if (gid.x >= cur.get_width() || gid.y >= cur.get_height()) return;\n"
     "    float4 c = cur.read(gid);\n"
     "    float4 h = hist.read(gid);\n"
     "    dst.write(mix(c, h, k), gid);\n"
     "}\n";

#pragma mark - 核心处理器

@interface MBBlur : NSObject
+ (instancetype)shared;
- (void)processCommandBuffer:(id<MTLCommandBuffer>)cb drawable:(id<CAMetalDrawable>)drawable;
@end

@implementation MBBlur {
    id<MTLDevice>                _device;
    id<MTLComputePipelineState>  _pso;
    id<MTLTexture>               _history;
    id<MTLTexture>               _scratch;
    BOOL                         _hasHistory;
    BOOL                         _disabled;   // 一旦初始化失败就永久关闭，避免每帧报错
}

+ (instancetype)shared {
    static MBBlur *inst;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ inst = [MBBlur new]; });
    return inst;
}

- (BOOL)setupWithDevice:(id<MTLDevice>)device {
    if (_pso) return YES;
    if (_disabled) return NO;
    if (!device) { _disabled = YES; return NO; }

    _device = device;
    NSError *err = nil;
    id<MTLLibrary> lib = [_device newLibraryWithSource:kBlurShaderSource options:nil error:&err];
    if (!lib) {
        MBLOG(@"shader 编译失败: %@", err);
        _disabled = YES;
        return NO;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:@"mb_blend"];
    if (!fn) { MBLOG(@"找不到 mb_blend 函数"); _disabled = YES; return NO; }

    _pso = [_device newComputePipelineStateWithFunction:fn error:&err];
    if (!_pso) { MBLOG(@"pipeline 创建失败: %@", err); _disabled = YES; return NO; }

    MBLOG(@"Metal 管线就绪: %@", _device.name);
    return YES;
}

- (void)ensureTargetsLike:(id<MTLTexture>)cur {
    if (_history && _history.width == cur.width && _history.height == cur.height
        && _history.pixelFormat == cur.pixelFormat) return;

    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:cur.pixelFormat
                                                                                width:cur.width
                                                                               height:cur.height
                                                                            mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    d.storageMode = MTLStorageModePrivate;
    _history = [_device newTextureWithDescriptor:d];
    _scratch = [_device newTextureWithDescriptor:d];
    _hasHistory = NO;   // 尺寸变了，历史失效
}

- (void)processCommandBuffer:(id<MTLCommandBuffer>)cb drawable:(id<CAMetalDrawable>)drawable {
    if (kBlurAmount <= 0.001f) return;
    if (_disabled) return;
    if (!cb || !drawable) return;

    id<MTLTexture> cur = drawable.texture;
    if (!cur) return;
    if (cur.sampleCount != 1) return;
    if (cur.width < 32 || cur.height < 32) return;

    MTLPixelFormat fmt = cur.pixelFormat;
    if (fmt != MTLPixelFormatBGRA8Unorm && fmt != MTLPixelFormatBGRA8Unorm_sRGB) {
        return;   // 只处理最常见的 drawable 格式
    }

    @synchronized (self) {
        if (![self setupWithDevice:cb.device]) return;

        [self ensureTargetsLike:cur];

        id<MTLBlitCommandEncoder> blit;

        // 第一帧（或分辨率刚变化）：只把当前画面存进历史，不做混合
        if (!_hasHistory) {
            blit = [cb blitCommandEncoder];
            [blit copyFromTexture:cur toTexture:_history];
            [blit endEncoding];
            _hasHistory = YES;
            return;
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:_pso];
        [enc setTexture:cur      atIndex:0];
        [enc setTexture:_history atIndex:1];
        [enc setTexture:_scratch atIndex:2];
        [enc setBytes:&kBlurAmount length:sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((cur.width + 7) / 8, (cur.height + 7) / 8, 1)
            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [enc endEncoding];

        blit = [cb blitCommandEncoder];
        [blit copyFromTexture:_scratch toTexture:cur];       // 模糊结果写回屏幕缓冲
        [blit copyFromTexture:_scratch toTexture:_history];  // 同时成为下一帧的历史
        [blit endEncoding];
    }
}

@end

#pragma mark - Hook: CAMetalLayer nextDrawable

typedef id (*NextDrawableFn)(id, SEL);
static NextDrawableFn gOrigNextDrawable = NULL;

static id mb_nextDrawable(id self, SEL _cmd) {
    @try {
        CAMetalLayer *layer = (CAMetalLayer *)self;
        // 默认 framebufferOnly=YES 时纹理不能被采样/拷贝，必须关掉才能做后处理
        if ([layer isKindOfClass:[CAMetalLayer class]] && layer.framebufferOnly) {
            layer.framebufferOnly = NO;
            MBLOG(@"layer.framebufferOnly -> NO (%dx%d fmt=%lu)",
                  (int)layer.drawableSize.width, (int)layer.drawableSize.height,
                  (unsigned long)layer.pixelFormat);
        }
    } @catch (NSException *e) { MBLOG(@"nextDrawable hook 异常: %@", e); }

    if (!gOrigNextDrawable) return nil;
    return gOrigNextDrawable(self, _cmd);
}

#pragma mark - Hook: MTLCommandBuffer presentDrawable 系列

// 每个 (类, 选择子) 的原始 IMP
static NSMutableDictionary<NSString *, NSValue *> *gOrigIMPs = nil;
static NSString *MBKey(Class cls, SEL sel) {
    return [NSString stringWithFormat:@"%s|%s", class_getName(cls), sel_getName(sel)];
}

static IMP MBOriginalIMP(id obj, SEL sel) {
    Class c = object_getClass(obj);
    while (c) {
        NSValue *v = gOrigIMPs[MBKey(c, sel)];
        if (v) return (IMP)(void *)v.pointerValue;
        c = class_getSuperclass(c);
    }
    return NULL;
}

static void mb_present_1(id self, SEL _cmd, id drawable) {
    @try { [[MBBlur shared] processCommandBuffer:(id<MTLCommandBuffer>)self
                                        drawable:(id<CAMetalDrawable>)drawable]; }
    @catch (NSException *e) { MBLOG(@"present 处理异常: %@", e); }
    IMP orig = MBOriginalIMP(self, _cmd);
    if (orig) ((void (*)(id, SEL, id))orig)(self, _cmd, drawable);
}

static void mb_present_atTime(id self, SEL _cmd, id drawable, double t) {
    @try { [[MBBlur shared] processCommandBuffer:(id<MTLCommandBuffer>)self
                                        drawable:(id<CAMetalDrawable>)drawable]; }
    @catch (NSException *e) { MBLOG(@"presentAtTime 异常: %@", e); }
    IMP orig = MBOriginalIMP(self, _cmd);
    if (orig) ((void (*)(id, SEL, id, double))orig)(self, _cmd, drawable, t);
}

static void mb_present_afterDuration(id self, SEL _cmd, id drawable, double d) {
    @try { [[MBBlur shared] processCommandBuffer:(id<MTLCommandBuffer>)self
                                        drawable:(id<CAMetalDrawable>)drawable]; }
    @catch (NSException *e) { MBLOG(@"presentAfterDuration 异常: %@", e); }
    IMP orig = MBOriginalIMP(self, _cmd);
    if (orig) ((void (*)(id, SEL, id, double))orig)(self, _cmd, drawable, d);
}

static void MBInstallHooks(void) {
    static BOOL installed = NO;
    if (installed) return;

    // 1) CAMetalLayer nextDrawable
    Method m = class_getInstanceMethod([CAMetalLayer class], @selector(nextDrawable));
    if (m && !gOrigNextDrawable) {
        gOrigNextDrawable = (NextDrawableFn)method_getImplementation(m);
        method_setImplementation(m, (IMP)mb_nextDrawable);
        MBLOG(@"已 hook -[CAMetalLayer nextDrawable]");
    }

    // 2) 找出所有实现了 presentDrawable* 的私有 command buffer 类并换实现
    if (!gOrigIMPs) gOrigIMPs = [NSMutableDictionary dictionary];

    int count = objc_getClassList(NULL, 0);
    if (count <= 0) return;
    Class *classes = (Class *)malloc(sizeof(Class) * count);
    if (!classes) return;
    objc_getClassList(classes, count);

    SEL sels[3] = { @selector(presentDrawable:),
                    @selector(presentDrawable:atTime:),
                    @selector(presentDrawable:afterMinimumDuration:) };
    IMP hooks[3] = { (IMP)mb_present_1, (IMP)mb_present_atTime, (IMP)mb_present_afterDuration };

    for (int i = 0; i < count; i++) {
        Class cls = classes[i];
        const char *name = class_getName(cls);
        if (!name) continue;
        if (!strstr(name, "CommandBuffer")) continue;   // 只看 command buffer 相关类

        for (int s = 0; s < 3; s++) {
            SEL sel = sels[s];
            Method meth = class_getInstanceMethod(cls, sel);
            if (!meth) continue;

            // 跳过"继承来的方法"，只处理真正实现它的类
            Class super = class_getSuperclass(cls);
            if (super) {
                Method sm = class_getInstanceMethod(super, sel);
                if (sm && method_getImplementation(sm) == method_getImplementation(meth)) continue;
            }
            if (gOrigIMPs[MBKey(cls, sel)]) continue;

            IMP old = method_setImplementation(meth, hooks[s]);
            if (old && old != hooks[s]) {
                gOrigIMPs[MBKey(cls, sel)] = [NSValue valueWithPointer:(const void *)old];
                MBLOG(@"已 hook %s -[%s]", sel_getName(sel), name);
            }
        }
    }
    free(classes);

    if (gOrigIMPs.count > 0) installed = YES;
}

#pragma mark - 入口

__attribute__((constructor))
static void MBInit(void) {
    @autoreleasepool {
        MBLOG(@"dylib 已加载，模糊强度 = %.2f", kBlurAmount);
        MBInstallHooks();

        // 部分 App 的 Metal 私有类晚于构造期出现，延迟重试几次
        for (NSNumber *delay in @[ @0.4, @1.5, @4.0 ]) {
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(delay.doubleValue * NSEC_PER_SEC)),
                           dispatch_get_main_queue(), ^{ MBInstallHooks(); });
        }
    }
}
