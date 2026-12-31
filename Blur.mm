//
//  MCMotionBlur v4 -- iOS motion blur injection dylib (no jailbreak / sideload)
//
//  What changed in v4:
//    v3 used its own UIWindow at a high window level. That window sat above the
//    game and swallowed touch input, so the game's on-screen controls stopped
//    responding. v4 attaches the floating controls as a plain subview of the
//    GAME'S OWN window instead. Touches outside our controls are then passed to
//    the game through normal UIKit subview hit-testing, which is reliable.
//
//  How the effect works:
//    Hook -[CAMetalLayer nextDrawable] -> turn framebufferOnly off so the final
//    screen texture is readable. Hook -[MTLCommandBuffer presentDrawable:...] ->
//    append a compute pass to the app's own command buffer before present:
//        out = mix(current, history, k)   (exponential trail / motion blur)
//    Then copy the result back into the drawable texture and store it as the new
//    history texture.
//
//  NOTE: this file is intentionally pure ASCII. Chinese UI strings are written
//  as \\uXXXX escapes so the source never gets mangled by a viewer that assumes
//  GBK / Latin-1.
//
//  Build: GitHub Actions (see README.md) or `bash build.sh` on macOS.
//

#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <UIKit/UIKit.h>
#import <string.h>
#import <stdlib.h>
#import <dispatch/dispatch.h>

// Default strength (0 ~ 0.9). Slider value is remembered after first change.
static float gBlurAmount = 0.35f;

static NSString *const kPrefsAmountKey = @"MCBlurAmount";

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

#pragma mark - Core processor

@interface MBBlur : NSObject
+ (instancetype)shared;
- (void)processCommandBuffer:(id<MTLCommandBuffer>)cb drawable:(id<CAMetalDrawable>)drawable;
@end

@implementation MBBlur {
    id<MTLDevice>               _device;
    id<MTLComputePipelineState> _pso;
    id<MTLTexture>              _history;
    id<MTLTexture>              _scratch;
    BOOL                        _hasHistory;
    BOOL                        _disabled;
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
    if (!lib) { MBLOG(@"shader compile failed: %@", err); _disabled = YES; return NO; }

    id<MTLFunction> fn = [lib newFunctionWithName:@"mb_blend"];
    if (!fn) { MBLOG(@"mb_blend not found"); _disabled = YES; return NO; }

    _pso = [_device newComputePipelineStateWithFunction:fn error:&err];
    if (!_pso) { MBLOG(@"pipeline failed: %@", err); _disabled = YES; return NO; }

    MBLOG(@"metal pipeline ready: %@", _device.name);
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
    _hasHistory = NO;
}

- (void)processCommandBuffer:(id<MTLCommandBuffer>)cb drawable:(id<CAMetalDrawable>)drawable {
    float amount = gBlurAmount;
    if (amount <= 0.001f) return;
    if (amount > 0.9f) amount = 0.9f;
    if (_disabled) return;
    if (!cb || !drawable) return;

    id<MTLTexture> cur = drawable.texture;
    if (!cur) return;
    if (cur.sampleCount != 1) return;
    if (cur.width < 32 || cur.height < 32) return;

    MTLPixelFormat fmt = cur.pixelFormat;
    if (fmt != MTLPixelFormatBGRA8Unorm && fmt != MTLPixelFormatBGRA8Unorm_sRGB) return;

    @synchronized (self) {
        if (![self setupWithDevice:cb.device]) return;
        [self ensureTargetsLike:cur];

        if (!_hasHistory) {
            id<MTLBlitCommandEncoder> blit0 = [cb blitCommandEncoder];
            [blit0 copyFromTexture:cur toTexture:_history];
            [blit0 endEncoding];
            _hasHistory = YES;
            return;
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:_pso];
        [enc setTexture:cur      atIndex:0];
        [enc setTexture:_history atIndex:1];
        [enc setTexture:_scratch atIndex:2];
        [enc setBytes:&amount length:sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((cur.width + 7) / 8, (cur.height + 7) / 8, 1)
            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [enc endEncoding];

        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromTexture:_scratch toTexture:cur];
        [blit copyFromTexture:_scratch toTexture:_history];
        [blit endEncoding];
    }
}

@end

#pragma mark - Pass-through container view

// hitTest returns nil when the hit lands on this view itself (not on a child),
// so touches outside our controls reach the game views underneath.
@interface MBPassthroughView : UIView
@end

@implementation MBPassthroughView
- (UIView *)hitTest:(CGPoint)point withEvent:(UIEvent *)event {
    UIView *v = [super hitTest:point withEvent:event];
    return (v == self) ? nil : v;
}
@end

#pragma mark - Floating controls (plain view, attached to the game window)

@interface MBOverlayView : MBPassthroughView
@end

@implementation MBOverlayView {
    UIButton *_fab;
    UIView   *_panel;
    UISlider *_slider;
    UILabel  *_valueLabel;
    BOOL      _panelShown;
    CGPoint   _fabCenter;
    BOOL      _didInitPos;
}

- (instancetype)initWithFrame:(CGRect)frame {
    self = [super initWithFrame:frame];
    if (self) {
        self.autoresizingMask = UIViewAutoresizingFlexibleWidth | UIViewAutoresizingFlexibleHeight;
        self.backgroundColor = [UIColor clearColor];
        [self buildControls];
    }
    return self;
}

- (void)buildControls {
    // Floating button, label is "Mo Hu" (blur) via unicode escapes.
    _fab = [UIButton buttonWithType:UIButtonTypeCustom];
    _fab.frame = CGRectMake(0, 0, 46, 46);
    _fab.layer.cornerRadius = 23;
    _fab.backgroundColor = [UIColor colorWithWhite:0.12 alpha:0.72];
    _fab.layer.borderWidth = 1.0;
    _fab.layer.borderColor = [UIColor colorWithWhite:1.0 alpha:0.35].CGColor;
    _fab.titleLabel.font = [UIFont boldSystemFontOfSize:13];
    [_fab setTitle:@"\u6a21\u7cca" forState:UIControlStateNormal];
    [_fab setTitleColor:[UIColor whiteColor] forState:UIControlStateNormal];
    [_fab addTarget:self action:@selector(togglePanel) forControlEvents:UIControlEventTouchUpInside];
    [_fab addGestureRecognizer:[[UIPanGestureRecognizer alloc] initWithTarget:self action:@selector(dragFab:)]];
    [self addSubview:_fab];

    // Panel
    _panel = [[UIView alloc] initWithFrame:CGRectMake(0, 0, 250, 104)];
    _panel.backgroundColor = [UIColor colorWithWhite:0.07 alpha:0.88];
    _panel.layer.cornerRadius = 16;
    _panel.layer.borderWidth = 0.5;
    _panel.layer.borderColor = [UIColor colorWithWhite:1.0 alpha:0.18].CGColor;
    _panel.clipsToBounds = YES;
    _panel.hidden = YES;
    [self addSubview:_panel];

    // Title: "Dong Tai Mo Hu"
    UILabel *title = [[UILabel alloc] initWithFrame:CGRectMake(16, 12, 120, 18)];
    title.text = @"\u52a8\u6001\u6a21\u7cca";
    title.font = [UIFont boldSystemFontOfSize:13];
    title.textColor = [UIColor whiteColor];
    [_panel addSubview:title];

    _valueLabel = [[UILabel alloc] initWithFrame:CGRectMake(100, 12, 134, 18)];
    _valueLabel.textAlignment = NSTextAlignmentRight;
    _valueLabel.font = [UIFont systemFontOfSize:12];
    _valueLabel.textColor = [UIColor colorWithWhite:1.0 alpha:0.65];
    [_panel addSubview:_valueLabel];

    _slider = [[UISlider alloc] initWithFrame:CGRectMake(14, 38, 222, 30)];
    _slider.minimumValue = 0.0f;
    _slider.maximumValue = 0.9f;
    _slider.value = gBlurAmount;
    [_slider addTarget:self action:@selector(sliderChanged:) forControlEvents:UIControlEventValueChanged];
    [_panel addSubview:_slider];

    // Hint: "0 = off, max = ghost trail"
    UILabel *hint = [[UILabel alloc] initWithFrame:CGRectMake(16, 74, 218, 14)];
    hint.text = @"0 = \u5173\u95ed    \u62c9\u6ee1 = \u9b3c\u5f71";
    hint.font = [UIFont systemFontOfSize:10];
    hint.textColor = [UIColor colorWithWhite:1.0 alpha:0.42];
    [_panel addSubview:hint];

    [self refreshValueLabel];
}

- (void)refreshValueLabel {
    int pct = (int)(_slider.value * 100.0f + 0.5f);
    _valueLabel.text = [NSString stringWithFormat:@"\u5f3a\u5ea6 %d%%", pct];
}

- (void)sliderChanged:(UISlider *)s {
    float v = s.value;
    if (v < 0.02f) v = 0.0f;   // far left = fully off
    gBlurAmount = v;
    [[NSUserDefaults standardUserDefaults] setFloat:v forKey:kPrefsAmountKey];
    [self refreshValueLabel];
}

- (void)togglePanel {
    _panelShown = !_panelShown;
    _panel.hidden = !_panelShown;
    [self layoutOverlay];
}

- (void)dragFab:(UIPanGestureRecognizer *)g {
    CGPoint t = [g translationInView:self];
    [g setTranslation:CGPointZero inView:self];
    _fabCenter = CGPointMake(_fabCenter.x + t.x, _fabCenter.y + t.y);
    [self layoutOverlay];
}

- (void)layoutOverlay {
    CGRect b = self.bounds;
    if (b.size.width < 10 || b.size.height < 10) return;

    if (!_didInitPos) {
        _fabCenter = CGPointMake(b.size.width - 78, 104);
        _didInitPos = YES;
    }
    CGFloat minX = 30, maxX = b.size.width - 30;
    CGFloat minY = 34, maxY = b.size.height - 34;
    if (_fabCenter.x < minX) _fabCenter.x = minX;
    if (_fabCenter.x > maxX) _fabCenter.x = maxX;
    if (_fabCenter.y < minY) _fabCenter.y = minY;
    if (_fabCenter.y > maxY) _fabCenter.y = maxY;
    _fab.center = _fabCenter;

    CGFloat pw = 250, ph = 104;
    CGFloat px = _fabCenter.x - pw + 23;
    if (px < 12) px = 12;
    if (px + pw > b.size.width - 12) px = b.size.width - pw - 12;

    CGFloat py = _fabCenter.y + 34;
    if (py + ph > b.size.height - 12) py = _fabCenter.y - ph - 34;
    if (py < 12) py = 12;
    _panel.frame = CGRectMake(px, py, pw, ph);
}

- (void)layoutSubviews {
    [super layoutSubviews];
    [self layoutOverlay];
}

@end

static UIView *gOverlay = nil;

static UIWindow *MBMainWindow(void) {
    UIApplication *app = [UIApplication sharedApplication];
    UIWindow *best = nil;
    for (UIWindow *w in app.windows) {
        if (w.isKeyWindow) return w;
        if (!best) best = w;
    }
    return best;
}

static void MBInstallOverlay(void) {
    static int tries = 0;
    dispatch_async(dispatch_get_main_queue(), ^{
        if (gOverlay != nil && gOverlay.superview != nil) return;

        UIWindow *win = MBMainWindow();
        if (!win) {
            if (tries++ < 80) {
                dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(0.5 * NSEC_PER_SEC)),
                               dispatch_get_main_queue(), ^{ MBInstallOverlay(); });
            } else {
                MBLOG(@"no window, overlay skipped");
            }
            return;
        }

        MBOverlayView *ov = [[MBOverlayView alloc] initWithFrame:win.bounds];
        [win addSubview:ov];
        gOverlay = ov;
        MBLOG(@"overlay attached, %dx%d", (int)win.bounds.size.width, (int)win.bounds.size.height);
    });
}

#pragma mark - Hook: CAMetalLayer nextDrawable

typedef id (*NextDrawableFn)(id, SEL);
static NextDrawableFn gOrigNextDrawable = NULL;

static id mb_nextDrawable(id self, SEL _cmd) {
    @try {
        CAMetalLayer *layer = (CAMetalLayer *)self;
        if ([layer isKindOfClass:[CAMetalLayer class]] && layer.framebufferOnly) {
            layer.framebufferOnly = NO;
        }
    } @catch (NSException *e) { MBLOG(@"nextDrawable exception: %@", e); }

    if (!gOrigNextDrawable) return nil;
    return gOrigNextDrawable(self, _cmd);
}

#pragma mark - Hook: MTLCommandBuffer presentDrawable family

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
    @catch (NSException *e) { MBLOG(@"present exception: %@", e); }
    IMP orig = MBOriginalIMP(self, _cmd);
    if (orig) ((void (*)(id, SEL, id))orig)(self, _cmd, drawable);
}

static void mb_present_atTime(id self, SEL _cmd, id drawable, double t) {
    @try { [[MBBlur shared] processCommandBuffer:(id<MTLCommandBuffer>)self
                                        drawable:(id<CAMetalDrawable>)drawable]; }
    @catch (NSException *e) { MBLOG(@"presentAtTime exception: %@", e); }
    IMP orig = MBOriginalIMP(self, _cmd);
    if (orig) ((void (*)(id, SEL, id, double))orig)(self, _cmd, drawable, t);
}

static void mb_present_afterDuration(id self, SEL _cmd, id drawable, double d) {
    @try { [[MBBlur shared] processCommandBuffer:(id<MTLCommandBuffer>)self
                                        drawable:(id<CAMetalDrawable>)drawable]; }
    @catch (NSException *e) { MBLOG(@"presentAfterDuration exception: %@", e); }
    IMP orig = MBOriginalIMP(self, _cmd);
    if (orig) ((void (*)(id, SEL, id, double))orig)(self, _cmd, drawable, d);
}

static void MBInstallHooks(void) {
    static BOOL installed = NO;
    if (installed) return;

    Method m = class_getInstanceMethod([CAMetalLayer class], @selector(nextDrawable));
    if (m && !gOrigNextDrawable) {
        gOrigNextDrawable = (NextDrawableFn)method_getImplementation(m);
        method_setImplementation(m, (IMP)mb_nextDrawable);
        MBLOG(@"hooked -[CAMetalLayer nextDrawable]");
    }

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
        if (!strstr(name, "CommandBuffer")) continue;

        for (int s = 0; s < 3; s++) {
            SEL sel = sels[s];
            Method meth = class_getInstanceMethod(cls, sel);
            if (!meth) continue;

            Class super = class_getSuperclass(cls);
            if (super) {
                Method sm = class_getInstanceMethod(super, sel);
                if (sm && method_getImplementation(sm) == method_getImplementation(meth)) continue;
            }
            if (gOrigIMPs[MBKey(cls, sel)]) continue;

            IMP old = method_setImplementation(meth, hooks[s]);
            if (old && old != hooks[s]) {
                gOrigIMPs[MBKey(cls, sel)] = [NSValue valueWithPointer:(const void *)old];
                MBLOG(@"hooked %s -[%s]", sel_getName(sel), name);
            }
        }
    }
    free(classes);

    if (gOrigIMPs.count > 0) installed = YES;
}

#pragma mark - Entry

__attribute__((constructor))
static void MBInit(void) {
    @autoreleasepool {
        id saved = [[NSUserDefaults standardUserDefaults] objectForKey:kPrefsAmountKey];
        if ([saved isKindOfClass:[NSNumber class]]) {
            float v = [(NSNumber *)saved floatValue];
            if (v >= 0.0f && v <= 0.9f) gBlurAmount = v;
        }

        MBLOG(@"dylib loaded, blur = %.2f", gBlurAmount);

        MBInstallHooks();
        MBInstallOverlay();

        for (NSNumber *delay in @[ @0.6, @2.0, @5.0 ]) {
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(delay.doubleValue * NSEC_PER_SEC)),
                           dispatch_get_main_queue(), ^{
                MBInstallHooks();
                MBInstallOverlay();
            });
        }
    }
}
