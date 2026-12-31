//
//  MCMotionBlur v5 -- iOS motion blur injection dylib (no jailbreak / sideload)
//
//  Changes in v5:
//    1. Blending now happens in a -[MTLCommandBuffer commit] hook instead of the
//       presentDrawable hook. Some engines (RenderDragon included) call
//       presentDrawable: BEFORE encoding their render passes, so appending work
//       there got overwritten. At commit time the app has finished encoding, so
//       our pass is guaranteed to run last.
//    2. The panel now shows live diagnostics: how many hooks installed, how many
//       frames blended, and the last skip reason. That tells us immediately why
//       nothing happens on a given device.
//    3. Pixel format check relaxed: any color format is blended, depth/stencil
//       skipped.
//
//  Kept from v4: floating controls are added as a subview of the GAME'S OWN
//  window (no extra UIWindow), so the game keeps receiving touch input.
//
//  NOTE: pure ASCII source; Chinese UI strings use \\uXXXX escapes.
//

#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <UIKit/UIKit.h>
#import <string.h>
#import <stdlib.h>
#import <dispatch/dispatch.h>

static float gBlurAmount = 0.75f;
static NSString *const kPrefsAmountKey = @"MCBlurAmount";

// ---- live diagnostics (read by the overlay panel) ----
static int            gHookCount = 0;
static unsigned long  gFrameCount = 0;
static NSString      *gLastReason = @"init";
static NSString      *gLastFmt = @"-";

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

// NOTE: raw numeric values are used on purpose. Some MTLPixelFormat enum
// constants (e.g. X24_Stencil8) are macOS-only and fail to compile for iOS.
static NSString *MBFormatName(MTLPixelFormat f) {
    switch ((NSUInteger)f) {
        case 70:  return @"RGBA8";
        case 71:  return @"RGBA8s";
        case 80:  return @"BGRA8";
        case 81:  return @"BGRA8s";
        case 90:  return @"RGB10A2";
        case 115: return @"RGBA16F";
        case 552: return @"10bit";
        default:  return @"other";
    }
}

// Metal depth/stencil formats all live in the 250..265 raw-value range.
static BOOL MBIsDepthOrStencil(MTLPixelFormat f) {
    NSUInteger v = (NSUInteger)f;
    return (v >= 250 && v <= 265);
}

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
    if (!device) { _disabled = YES; gLastReason = @"no-device"; return NO; }

    _device = device;
    NSError *err = nil;
    id<MTLLibrary> lib = [_device newLibraryWithSource:kBlurShaderSource options:nil error:&err];
    if (!lib) { MBLOG(@"shader compile failed: %@", err); _disabled = YES; gLastReason = @"shader-fail"; return NO; }

    id<MTLFunction> fn = [lib newFunctionWithName:@"mb_blend"];
    if (!fn) { _disabled = YES; gLastReason = @"no-func"; return NO; }

    _pso = [_device newComputePipelineStateWithFunction:fn error:&err];
    if (!_pso) { MBLOG(@"pipeline failed: %@", err); _disabled = YES; gLastReason = @"pipe-fail"; return NO; }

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

    if (!cb || !drawable) { gLastReason = @"no-cb"; return; }
    if (amount <= 0.001f) { gLastReason = @"off"; return; }
    if (_disabled) { gLastReason = @"disabled"; return; }

    id<MTLTexture> cur = drawable.texture;
    if (!cur) { gLastReason = @"no-tex"; return; }
    gLastFmt = MBFormatName(cur.pixelFormat);

    if (cur.sampleCount != 1) { gLastReason = @"msaa"; return; }
    if (cur.width < 32 || cur.height < 32) { gLastReason = @"small"; return; }
    if (MBIsDepthOrStencil(cur.pixelFormat)) { gLastReason = @"depth"; return; }

    if (amount > 0.985f) amount = 0.985f;

    @synchronized (self) {
        if (![self setupWithDevice:cb.device]) return;
        [self ensureTargetsLike:cur];

        if (!_hasHistory) {
            @try {
                id<MTLBlitCommandEncoder> blit0 = [cb blitCommandEncoder];
                [blit0 copyFromTexture:cur toTexture:_history];
                [blit0 endEncoding];
            } @catch (NSException *e) { gLastReason = @"blit-fail"; return; }
            _hasHistory = YES;
            gLastReason = @"hist0";
            return;
        }

        @try {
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
        } @catch (NSException *e) {
            gLastReason = @"enc-fail";
            return;
        }

        gFrameCount++;
        gLastReason = @"ok";
    }
}

@end

static void MBShowDiagAlert(void);   // defined further down

#pragma mark - Pass-through container view

@interface MBPassthroughView : UIView
@end

@implementation MBPassthroughView
- (UIView *)hitTest:(CGPoint)point withEvent:(UIEvent *)event {
    UIView *v = [super hitTest:point withEvent:event];
    return (v == self) ? nil : v;
}
@end

#pragma mark - Floating controls (attached to the game window)

@interface MBOverlayView : MBPassthroughView
@end

@implementation MBOverlayView {
    UIButton *_fab;
    UIView   *_panel;
    UISlider *_slider;
    UILabel  *_valueLabel;
    UILabel  *_statusLabel;
    NSTimer  *_statusTimer;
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
    // "Mo Hu" (blur)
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
    // long-press the round button to re-open the diagnostics popup
    UILongPressGestureRecognizer *lp =
        [[UILongPressGestureRecognizer alloc] initWithTarget:self action:@selector(longPressDiag:)];
    lp.minimumPressDuration = 0.8;
    [_fab addGestureRecognizer:lp];
    [self addSubview:_fab];

    _panel = [[UIView alloc] initWithFrame:CGRectMake(0, 0, 250, 132)];
    _panel.backgroundColor = [UIColor colorWithWhite:0.07 alpha:0.88];
    _panel.layer.cornerRadius = 16;
    _panel.layer.borderWidth = 0.5;
    _panel.layer.borderColor = [UIColor colorWithWhite:1.0 alpha:0.18].CGColor;
    _panel.clipsToBounds = YES;
    _panel.hidden = YES;
    [self addSubview:_panel];

    // "Dong Tai Mo Hu"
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
    _slider.maximumValue = 0.985f;
    _slider.value = gBlurAmount;
    [_slider addTarget:self action:@selector(sliderChanged:) forControlEvents:UIControlEventValueChanged];
    [_panel addSubview:_slider];

    // "0 = off, max = ghost trail"
    UILabel *hint = [[UILabel alloc] initWithFrame:CGRectMake(16, 72, 218, 14)];
    hint.text = @"0 = \u5173\u95ed    \u62c9\u6ee1 = \u9b3c\u5f71";
    hint.font = [UIFont systemFontOfSize:10];
    hint.textColor = [UIColor colorWithWhite:1.0 alpha:0.42];
    [_panel addSubview:hint];

    _statusLabel = [[UILabel alloc] initWithFrame:CGRectMake(16, 92, 218, 28)];
    _statusLabel.numberOfLines = 2;
    _statusLabel.font = [UIFont systemFontOfSize:9];
    _statusLabel.textColor = [UIColor colorWithWhite:1.0 alpha:0.55];
    _statusLabel.text = @"hook=0 frame=0";
    [_panel addSubview:_statusLabel];

    [self refreshValueLabel];
}

- (void)refreshValueLabel {
    int pct = (int)(_slider.value * 100.0f + 0.5f);
    _valueLabel.text = [NSString stringWithFormat:@"\u5f3a\u5ea6 %d%%", pct];
}

- (void)refreshStatus {
    _statusLabel.text = [NSString stringWithFormat:@"hook=%d frame=%lu  %@ / %@",
                         gHookCount, gFrameCount, gLastReason, gLastFmt];
}

- (void)sliderChanged:(UISlider *)s {
    float v = s.value;
    if (v < 0.02f) v = 0.0f;
    gBlurAmount = v;
    [[NSUserDefaults standardUserDefaults] setFloat:v forKey:kPrefsAmountKey];
    [self refreshValueLabel];
}

- (void)togglePanel {
    _panelShown = !_panelShown;
    _panel.hidden = !_panelShown;
    [self layoutOverlay];

    if (_panelShown) {
        [self refreshStatus];
        _statusTimer = [NSTimer scheduledTimerWithTimeInterval:0.5
                                                        target:self
                                                      selector:@selector(refreshStatus)
                                                      userInfo:nil
                                                       repeats:YES];
    } else {
        [_statusTimer invalidate];
        _statusTimer = nil;
    }
}

- (void)longPressDiag:(UILongPressGestureRecognizer *)g {
    if (g.state == UIGestureRecognizerStateBegan) MBShowDiagAlert();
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

    CGFloat pw = 250, ph = 132;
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

#pragma mark - Hooks: record drawable on present, blend on commit

static char kDrawableKey;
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
    if (drawable) objc_setAssociatedObject(self, &kDrawableKey, drawable, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    IMP orig = MBOriginalIMP(self, _cmd);
    if (orig) ((void (*)(id, SEL, id))orig)(self, _cmd, drawable);
}

static void mb_present_atTime(id self, SEL _cmd, id drawable, double t) {
    if (drawable) objc_setAssociatedObject(self, &kDrawableKey, drawable, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    IMP orig = MBOriginalIMP(self, _cmd);
    if (orig) ((void (*)(id, SEL, id, double))orig)(self, _cmd, drawable, t);
}

static void mb_present_afterDuration(id self, SEL _cmd, id drawable, double d) {
    if (drawable) objc_setAssociatedObject(self, &kDrawableKey, drawable, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    IMP orig = MBOriginalIMP(self, _cmd);
    if (orig) ((void (*)(id, SEL, id, double))orig)(self, _cmd, drawable, d);
}

static void mb_commit(id self, SEL _cmd) {
    id drawable = objc_getAssociatedObject(self, &kDrawableKey);
    if (drawable) {
        objc_setAssociatedObject(self, &kDrawableKey, nil, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        @try {
            [[MBBlur shared] processCommandBuffer:(id<MTLCommandBuffer>)self
                                        drawable:(id<CAMetalDrawable>)drawable];
        } @catch (NSException *e) { gLastReason = @"commit-fail"; }
    } else {
        gLastReason = @"no-drawable";
    }

    IMP orig = MBOriginalIMP(self, _cmd);
    if (orig) ((void (*)(id, SEL))orig)(self, _cmd);
}

static void MBHookClassIfImplements(Class cls, SEL sel, IMP hook, const char *name) {
    Method meth = class_getInstanceMethod(cls, sel);
    if (!meth) return;

    Class super = class_getSuperclass(cls);
    if (super) {
        Method sm = class_getInstanceMethod(super, sel);
        if (sm && method_getImplementation(sm) == method_getImplementation(meth)) return;
    }
    if (gOrigIMPs[MBKey(cls, sel)]) return;

    IMP old = method_setImplementation(meth, hook);
    if (old && old != hook) {
        gOrigIMPs[MBKey(cls, sel)] = [NSValue valueWithPointer:(const void *)old];
        gHookCount++;
        MBLOG(@"hooked %s -[%s]", sel_getName(sel), name);
    }
}

#pragma mark - Hook: command buffer creation (dynamic class coverage)

static void MBHookOneCommandBufferClass(Class c);

static id mb_queue_commandBuffer(id self, SEL _cmd) {
    IMP orig = MBOriginalIMP(self, _cmd);
    id cb = orig ? ((id (*)(id, SEL))orig)(self, _cmd) : nil;
    if (cb) MBHookOneCommandBufferClass(object_getClass(cb));
    return cb;
}

static id mb_queue_commandBufferWithDescriptor(id self, SEL _cmd, id desc) {
    IMP orig = MBOriginalIMP(self, _cmd);
    id cb = orig ? ((id (*)(id, SEL, id))orig)(self, _cmd, desc) : nil;
    if (cb) MBHookOneCommandBufferClass(object_getClass(cb));
    return cb;
}

static void MBHookOneCommandBufferClass(Class c) {
    if (!c) return;
    const char *n = class_getName(c);
    MBHookClassIfImplements(c, @selector(presentDrawable:), (IMP)mb_present_1, n);
    MBHookClassIfImplements(c, @selector(presentDrawable:atTime:), (IMP)mb_present_atTime, n);
    MBHookClassIfImplements(c, @selector(presentDrawable:afterMinimumDuration:),
                            (IMP)mb_present_afterDuration, n);
    MBHookClassIfImplements(c, @selector(commit), (IMP)mb_commit, n);
}

static void MBInstallQueueHooks(void) {
    static BOOL done = NO;
    if (done) return;

    int count = objc_getClassList(NULL, 0);
    if (count <= 0) return;
    Class *classes = (Class *)malloc(sizeof(Class) * count);
    if (!classes) return;
    objc_getClassList(classes, count);

    for (int i = 0; i < count; i++) {
        Class cls = classes[i];
        const char *name = class_getName(cls);
        if (!name) continue;
        if (!strstr(name, "CommandQueue")) continue;

        MBHookClassIfImplements(cls, @selector(commandBuffer), (IMP)mb_queue_commandBuffer, name);
        MBHookClassIfImplements(cls, @selector(commandBufferWithDescriptor:),
                                (IMP)mb_queue_commandBufferWithDescriptor, name);
    }
    free(classes);
    done = YES;
}

#pragma mark - Diagnostics popup

static void MBShowDiagAlert(void) {
    dispatch_async(dispatch_get_main_queue(), ^{
        UIWindow *win = MBMainWindow();
        UIViewController *vc = win.rootViewController;
        if (!vc) return;
        while (vc.presentedViewController) vc = vc.presentedViewController;

        NSString *msg = [NSString stringWithFormat:@"hook=%d  frame=%lu\nreason=%@  fmt=%@",
                         gHookCount, gFrameCount, gLastReason, gLastFmt];
        UIAlertController *ac = [UIAlertController alertControllerWithTitle:@"MCBlur v6"
                                                                   message:msg
                                                            preferredStyle:UIAlertControllerStyleAlert];
        [ac addAction:[UIAlertAction actionWithTitle:@"OK" style:UIAlertActionStyleDefault handler:nil]];
        [vc presentViewController:ac animated:NO completion:nil];
    });
}

static void MBInstallHooks(void) {
    static BOOL installed = NO;
    if (installed) return;

    Method m = class_getInstanceMethod([CAMetalLayer class], @selector(nextDrawable));
    if (m && !gOrigNextDrawable) {
        gOrigNextDrawable = (NextDrawableFn)method_getImplementation(m);
        method_setImplementation(m, (IMP)mb_nextDrawable);
        gHookCount++;
        MBLOG(@"hooked -[CAMetalLayer nextDrawable]");
    }

    if (!gOrigIMPs) gOrigIMPs = [NSMutableDictionary dictionary];

    int count = objc_getClassList(NULL, 0);
    if (count <= 0) return;
    Class *classes = (Class *)malloc(sizeof(Class) * count);
    if (!classes) return;
    objc_getClassList(classes, count);

    for (int i = 0; i < count; i++) {
        Class cls = classes[i];
        const char *name = class_getName(cls);
        if (!name) continue;
        if (!strstr(name, "CommandBuffer")) continue;

        MBHookClassIfImplements(cls, @selector(presentDrawable:),
                                (IMP)mb_present_1, name);
        MBHookClassIfImplements(cls, @selector(presentDrawable:atTime:),
                                (IMP)mb_present_atTime, name);
        MBHookClassIfImplements(cls, @selector(presentDrawable:afterMinimumDuration:),
                                (IMP)mb_present_afterDuration, name);
        MBHookClassIfImplements(cls, @selector(commit), (IMP)mb_commit, name);
    }
    free(classes);

    if (gHookCount > 0) installed = YES;
}

#pragma mark - Entry

__attribute__((constructor))
static void MBInit(void) {
    @autoreleasepool {
        id saved = [[NSUserDefaults standardUserDefaults] objectForKey:kPrefsAmountKey];
        if ([saved isKindOfClass:[NSNumber class]]) {
            float v = [(NSNumber *)saved floatValue];
            if (v >= 0.0f && v <= 0.985f) gBlurAmount = v;
        }

        MBLOG(@"dylib loaded, blur = %.2f", gBlurAmount);

        MBInstallHooks();
        MBInstallQueueHooks();
        MBInstallOverlay();
        // show the diagnostic popup once, after the game window exists
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(9.0 * NSEC_PER_SEC)),
                       dispatch_get_main_queue(), ^{ MBShowDiagAlert(); });

        for (NSNumber *delay in @[ @0.6, @2.0, @5.0, @12.0 ]) {
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(delay.doubleValue * NSEC_PER_SEC)),
                           dispatch_get_main_queue(), ^{
                MBInstallHooks();
                MBInstallQueueHooks();
                MBInstallOverlay();
            });
        }
    }
}
