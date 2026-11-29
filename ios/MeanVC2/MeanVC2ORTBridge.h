#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/// Objective-C++ value wrapper around the public ONNX Runtime C API.
/// Input NSData is retained because CreateTensorWithDataAsOrtValue borrows
/// the caller-owned tensor buffer.
@interface MeanVC2ORTValue : NSObject {
@private
    void *_handle;
    NSData *_backingData;
}

- (instancetype)initWithFloatData:(NSData *)data
                             shape:(NSArray<NSNumber *> *)shape
                             error:(NSError * _Nullable * _Nullable)error
    NS_SWIFT_NAME(init(floatData:shape:));

- (instancetype)initWithInt64Data:(NSData *)data
                             shape:(NSArray<NSNumber *> *)shape
                             error:(NSError * _Nullable * _Nullable)error
    NS_SWIFT_NAME(init(int64Data:shape:));

- (NSData *)floatDataWithError:(NSError * _Nullable * _Nullable)error
    NS_SWIFT_NAME(floatData());

- (instancetype)init NS_UNAVAILABLE;
+ (instancetype)new NS_UNAVAILABLE;
@end

@interface MeanVC2ORTSession : NSObject {
@private
    void *_handle;
}

- (instancetype)initWithModelPath:(NSString *)modelPath
                           threads:(NSInteger)threads
                             error:(NSError * _Nullable * _Nullable)error
    NS_SWIFT_NAME(init(modelPath:threads:));

- (NSDictionary<NSString *, MeanVC2ORTValue *> *)runWithInputs:(NSDictionary<NSString *, MeanVC2ORTValue *> *)inputs
                                                   outputNames:(NSArray<NSString *> *)outputNames
                                                         error:(NSError * _Nullable * _Nullable)error
    NS_SWIFT_NAME(run(withInputs:outputNames:));

- (instancetype)init NS_UNAVAILABLE;
+ (instancetype)new NS_UNAVAILABLE;
@end

NS_ASSUME_NONNULL_END
