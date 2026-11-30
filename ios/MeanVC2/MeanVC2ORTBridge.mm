#import "MeanVC2ORTBridge.h"
#import <onnxruntime_c_api.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <limits>
#include <vector>

static NSString *const MeanVC2ORTErrorDomain = @"jp.yanyantukebo.meanvc2.onnxruntime";

static const OrtApi *MeanVC2GetAPI(void) {
    static const OrtApi *api = nullptr;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        const OrtApiBase *base = OrtGetApiBase();
        api = base ? base->GetApi(ORT_API_VERSION) : nullptr;
    });
    return api;
}

static NSError *MeanVC2MakeError(NSInteger code, NSString *message) {
    return [NSError errorWithDomain:MeanVC2ORTErrorDomain
                               code:code
                           userInfo:@{NSLocalizedDescriptionKey: message}];
}

static NSError *MeanVC2ConsumeStatus(OrtStatus *status) {
    if (status == nullptr) return nil;
    const OrtApi *api = MeanVC2GetAPI();
    const char *rawMessage = api ? api->GetErrorMessage(status) : nullptr;
    const NSInteger code = api ? (NSInteger)api->GetErrorCode(status) : -1;
    NSString *message = rawMessage
        ? [NSString stringWithUTF8String:rawMessage]
        : @"Unknown ONNX Runtime error";
    if (api) api->ReleaseStatus(status);
    return MeanVC2MakeError(code, message);
}

static void MeanVC2AssignError(NSError * _Nullable * _Nullable output, NSError *value) {
    if (output != nullptr) *output = value;
}

static OrtEnv *MeanVC2GetEnvironment(NSError * _Nullable * _Nullable error) {
    static OrtEnv *environment = nullptr;
    static NSError *environmentError = nil;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        const OrtApi *api = MeanVC2GetAPI();
        if (api == nullptr) {
            environmentError = MeanVC2MakeError(-1, @"ONNX Runtime C API is unavailable");
            return;
        }
        OrtStatus *status = api->CreateEnv(
            ORT_LOGGING_LEVEL_WARNING,
            "MeanVC2",
            &environment
        );
        if (status != nullptr) environmentError = MeanVC2ConsumeStatus(status);
    });
    if (environmentError != nil || environment == nullptr) {
        MeanVC2AssignError(
            error,
            environmentError ?: MeanVC2MakeError(-1, @"ONNX Runtime environment was not created")
        );
        return nullptr;
    }
    return environment;
}

static BOOL MeanVC2CreateTensor(
    NSData *data,
    NSArray<NSNumber *> *shape,
    ONNXTensorElementDataType elementType,
    size_t elementSize,
    OrtValue **output,
    NSError * _Nullable * _Nullable error
) {
    const OrtApi *api = MeanVC2GetAPI();
    if (api == nullptr) {
        MeanVC2AssignError(error, MeanVC2MakeError(-1, @"ONNX Runtime C API is unavailable"));
        return NO;
    }

    std::vector<int64_t> dimensions;
    dimensions.reserve(shape.count);
    size_t elementCount = 1;
    for (NSNumber *number in shape) {
        const int64_t dimension = number.longLongValue;
        if (dimension < 0) {
            MeanVC2AssignError(error, MeanVC2MakeError(-2, @"Tensor dimensions must be non-negative"));
            return NO;
        }
        dimensions.push_back(dimension);
        if (dimension == 0) {
            elementCount = 0;
        } else if (elementCount != 0) {
            const size_t value = (size_t)dimension;
            if (elementCount > std::numeric_limits<size_t>::max() / value) {
                MeanVC2AssignError(error, MeanVC2MakeError(-2, @"Tensor element count overflows size_t"));
                return NO;
            }
            elementCount *= value;
        }
    }

    if (elementCount > std::numeric_limits<size_t>::max() / elementSize) {
        MeanVC2AssignError(error, MeanVC2MakeError(-2, @"Tensor byte count overflows size_t"));
        return NO;
    }
    const size_t expectedBytes = elementCount * elementSize;
    if (data.length != expectedBytes) {
        MeanVC2AssignError(error, MeanVC2MakeError(
            -2,
            [NSString stringWithFormat:@"Tensor data length mismatch: expected %zu bytes, got %lu",
             expectedBytes, (unsigned long)data.length]
        ));
        return NO;
    }

    OrtMemoryInfo *memoryInfo = nullptr;
    OrtStatus *status = api->CreateCpuMemoryInfo(
        OrtArenaAllocator,
        OrtMemTypeDefault,
        &memoryInfo
    );
    if (status != nullptr) {
        MeanVC2AssignError(error, MeanVC2ConsumeStatus(status));
        return NO;
    }

    static uint8_t emptyTensorStorage = 0;
    void *buffer = data.length > 0 ? (void *)data.bytes : (void *)&emptyTensorStorage;
    OrtValue *value = nullptr;
    status = api->CreateTensorWithDataAsOrtValue(
        memoryInfo,
        buffer,
        data.length,
        dimensions.empty() ? nullptr : dimensions.data(),
        dimensions.size(),
        elementType,
        &value
    );
    api->ReleaseMemoryInfo(memoryInfo);

    if (status != nullptr) {
        MeanVC2AssignError(error, MeanVC2ConsumeStatus(status));
        return NO;
    }
    *output = value;
    return YES;
}

@interface MeanVC2ORTValue ()
- (instancetype)initWithOrtValue:(OrtValue *)value;
- (OrtValue *)ortValue;
@end

@implementation MeanVC2ORTValue

- (instancetype)initWithFloatData:(NSData *)data
                             shape:(NSArray<NSNumber *> *)shape
                             error:(NSError * _Nullable * _Nullable)error {
    self = [super init];
    if (self == nil) return nil;

    NSData *ownedData = [data copy];
    OrtValue *value = nullptr;
    if (!MeanVC2CreateTensor(
        ownedData, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        sizeof(float), &value, error
    )) return nil;

    _handle = value;
    _backingData = ownedData;
    return self;
}

- (instancetype)initWithInt64Data:(NSData *)data
                             shape:(NSArray<NSNumber *> *)shape
                             error:(NSError * _Nullable * _Nullable)error {
    self = [super init];
    if (self == nil) return nil;

    NSData *ownedData = [data copy];
    OrtValue *value = nullptr;
    if (!MeanVC2CreateTensor(
        ownedData, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
        sizeof(int64_t), &value, error
    )) return nil;

    _handle = value;
    _backingData = ownedData;
    return self;
}

- (instancetype)initWithOrtValue:(OrtValue *)value {
    self = [super init];
    if (self == nil) {
        if (value != nullptr) MeanVC2GetAPI()->ReleaseValue(value);
        return nil;
    }
    _handle = value;
    return self;
}

- (OrtValue *)ortValue {
    return (OrtValue *)_handle;
}

- (NSData *)floatDataWithError:(NSError * _Nullable * _Nullable)error {
    OrtValue *value = (OrtValue *)_handle;
    const OrtApi *api = MeanVC2GetAPI();
    if (value == nullptr || api == nullptr) {
        MeanVC2AssignError(error, MeanVC2MakeError(-3, @"Tensor handle is unavailable"));
        return nil;
    }

    OrtTensorTypeAndShapeInfo *info = nullptr;
    OrtStatus *status = api->GetTensorTypeAndShape(value, &info);
    if (status != nullptr) {
        MeanVC2AssignError(error, MeanVC2ConsumeStatus(status));
        return nil;
    }

    ONNXTensorElementDataType elementType = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    status = api->GetTensorElementType(info, &elementType);
    if (status != nullptr) {
        api->ReleaseTensorTypeAndShapeInfo(info);
        MeanVC2AssignError(error, MeanVC2ConsumeStatus(status));
        return nil;
    }

    size_t elementCount = 0;
    status = api->GetTensorShapeElementCount(info, &elementCount);
    api->ReleaseTensorTypeAndShapeInfo(info);
    if (status != nullptr) {
        MeanVC2AssignError(error, MeanVC2ConsumeStatus(status));
        return nil;
    }
    if (elementType != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        MeanVC2AssignError(error, MeanVC2MakeError(-3, @"Requested Float32 data from a non-Float32 tensor"));
        return nil;
    }
    if (elementCount == 0) return [NSData data];
    if (elementCount > std::numeric_limits<size_t>::max() / sizeof(float)) {
        MeanVC2AssignError(error, MeanVC2MakeError(-3, @"Output tensor byte count overflows size_t"));
        return nil;
    }

    void *rawData = nullptr;
    status = api->GetTensorMutableData(value, &rawData);
    if (status != nullptr) {
        MeanVC2AssignError(error, MeanVC2ConsumeStatus(status));
        return nil;
    }
    if (rawData == nullptr) {
        MeanVC2AssignError(error, MeanVC2MakeError(-3, @"ONNX Runtime returned a null tensor buffer"));
        return nil;
    }
    return [NSData dataWithBytes:rawData length:elementCount * sizeof(float)];
}

- (void)dealloc {
    if (_handle != nullptr) {
        const OrtApi *api = MeanVC2GetAPI();
        if (api != nullptr) api->ReleaseValue((OrtValue *)_handle);
        _handle = nullptr;
    }
}

@end

@implementation MeanVC2ORTSession

- (instancetype)initWithModelPath:(NSString *)modelPath
                           threads:(NSInteger)threads
                             error:(NSError * _Nullable * _Nullable)error {
    self = [super init];
    if (self == nil) return nil;
    if (modelPath.length == 0) {
        MeanVC2AssignError(error, MeanVC2MakeError(-4, @"Model path is empty"));
        return nil;
    }

    OrtEnv *environment = MeanVC2GetEnvironment(error);
    const OrtApi *api = MeanVC2GetAPI();
    if (environment == nullptr || api == nullptr) return nil;

    OrtSessionOptions *options = nullptr;
    OrtStatus *status = api->CreateSessionOptions(&options);
    if (status != nullptr) {
        MeanVC2AssignError(error, MeanVC2ConsumeStatus(status));
        return nil;
    }

    const NSInteger boundedThreads = std::max<NSInteger>(1, std::min<NSInteger>(threads, INT_MAX));
    // Match the pinned Python reference runner: intra-op=2 by default,
    // inter-op=1, sequential graph execution, and full graph optimization.
    status = api->SetIntraOpNumThreads(options, (int)boundedThreads);
    if (status == nullptr) status = api->SetInterOpNumThreads(options, 1);
    if (status == nullptr) status = api->SetExecutionMode(options, ORT_SEQUENTIAL);
    if (status == nullptr) status = api->SetGraphOptimizationLevel(options, ORT_ENABLE_ALL);
    if (status != nullptr) {
        api->ReleaseSessionOptions(options);
        MeanVC2AssignError(error, MeanVC2ConsumeStatus(status));
        return nil;
    }

    OrtSession *session = nullptr;
    status = api->CreateSession(
        environment,
        modelPath.fileSystemRepresentation,
        options,
        &session
    );
    api->ReleaseSessionOptions(options);
    if (status != nullptr) {
        MeanVC2AssignError(error, MeanVC2ConsumeStatus(status));
        return nil;
    }
    _handle = session;
    return self;
}

- (NSDictionary<NSString *, MeanVC2ORTValue *> *)runWithInputs:(NSDictionary<NSString *, MeanVC2ORTValue *> *)inputs
                                                   outputNames:(NSArray<NSString *> *)outputNames
                                                         error:(NSError * _Nullable * _Nullable)error {
    const OrtApi *api = MeanVC2GetAPI();
    OrtSession *session = (OrtSession *)_handle;
    if (api == nullptr || session == nullptr || inputs.count == 0 || outputNames.count == 0) {
        MeanVC2AssignError(error, MeanVC2MakeError(-5, @"Session, inputs, or outputs are unavailable"));
        return nil;
    }

    NSArray<NSString *> *inputKeys = [[inputs allKeys] sortedArrayUsingSelector:@selector(compare:)];
    NSArray<NSString *> *sortedOutputs = [outputNames sortedArrayUsingSelector:@selector(compare:)];

    std::vector<const char *> inputNames;
    std::vector<const OrtValue *> inputValues;
    inputNames.reserve(inputKeys.count);
    inputValues.reserve(inputKeys.count);
    for (NSString *name in inputKeys) {
        MeanVC2ORTValue *value = inputs[name];
        const char *utf8Name = name.UTF8String;
        if (value == nil || [value ortValue] == nullptr || utf8Name == nullptr) {
            MeanVC2AssignError(error, MeanVC2MakeError(-5, @"Input tensor name or value is invalid"));
            return nil;
        }
        inputNames.push_back(utf8Name);
        inputValues.push_back([value ortValue]);
    }

    std::vector<const char *> outputNamePointers;
    std::vector<OrtValue *> outputValues(sortedOutputs.count, nullptr);
    outputNamePointers.reserve(sortedOutputs.count);
    for (NSString *name in sortedOutputs) {
        const char *utf8Name = name.UTF8String;
        if (utf8Name == nullptr) {
            MeanVC2AssignError(error, MeanVC2MakeError(-5, @"Output tensor name is invalid"));
            return nil;
        }
        outputNamePointers.push_back(utf8Name);
    }

    OrtStatus *status = api->Run(
        session,
        nullptr,
        inputNames.data(),
        inputValues.data(),
        inputNames.size(),
        outputNamePointers.data(),
        outputNamePointers.size(),
        outputValues.data()
    );
    if (status != nullptr) {
        NSError *failure = MeanVC2ConsumeStatus(status);
        for (OrtValue *value : outputValues) {
            if (value != nullptr) api->ReleaseValue(value);
        }
        MeanVC2AssignError(error, failure);
        return nil;
    }

    NSMutableDictionary<NSString *, MeanVC2ORTValue *> *result =
        [NSMutableDictionary dictionaryWithCapacity:sortedOutputs.count];
    for (NSUInteger index = 0; index < sortedOutputs.count; ++index) {
        OrtValue *rawValue = outputValues[index];
        outputValues[index] = nullptr;
        if (rawValue == nullptr) {
            for (OrtValue *remaining : outputValues) {
                if (remaining != nullptr) api->ReleaseValue(remaining);
            }
            MeanVC2AssignError(error, MeanVC2MakeError(-5, @"ONNX Runtime omitted a requested output"));
            return nil;
        }
        MeanVC2ORTValue *wrapped = [[MeanVC2ORTValue alloc] initWithOrtValue:rawValue];
        if (wrapped == nil) {
            for (OrtValue *remaining : outputValues) {
                if (remaining != nullptr) api->ReleaseValue(remaining);
            }
            MeanVC2AssignError(error, MeanVC2MakeError(-5, @"Unable to wrap ONNX Runtime output"));
            return nil;
        }
        result[sortedOutputs[index]] = wrapped;
    }
    return result;
}

- (void)dealloc {
    if (_handle != nullptr) {
        const OrtApi *api = MeanVC2GetAPI();
        if (api != nullptr) api->ReleaseSession((OrtSession *)_handle);
        _handle = nullptr;
    }
}

@end
