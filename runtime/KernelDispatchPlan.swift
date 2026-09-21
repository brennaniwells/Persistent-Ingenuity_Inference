// Phase 4: validated fused-kernel dispatch planning.
//
// This file is intentionally Metal-independent so the executor can validate
// a dispatch before creating an MTLComputeCommandEncoder. The resulting plan
// is the single source of truth for kernel selection and grid geometry.

struct KernelDispatchShape: Equatable {
    let threadsPerThreadgroup: Int
    let threadgroupsPerGrid: Int

    init(threadsPerThreadgroup: Int, threadgroupsPerGrid: Int) throws {
        guard threadsPerThreadgroup > 0 else {
            throw KernelDispatchPlanError.invalidShape("threadsPerThreadgroup must be positive")
        }
        guard threadgroupsPerGrid > 0 else {
            throw KernelDispatchPlanError.invalidShape("threadgroupsPerGrid must be positive")
        }
        self.threadsPerThreadgroup = threadsPerThreadgroup
        self.threadgroupsPerGrid = threadgroupsPerGrid
    }

    func checkedTotalThreads() throws -> Int {
        guard let total = threadsPerThreadgroup.multipliedReportingOverflow(by: threadgroupsPerGrid).partialValue as Int?,
              !threadsPerThreadgroup.multipliedReportingOverflow(by: threadgroupsPerGrid).overflow else {
            throw KernelDispatchPlanError.overflow("total thread count")
        }
        return total
    }
}

enum FusedKernelStage: String, CaseIterable {
    case rmsnormQKV = "rmsnorm_qkv_f16"
    case attentionDecode = "attention_decode_f16"
    case mlpFused = "mlp_fused_f16"
}

struct KernelDispatchPlan: Equatable {
    let stage: FusedKernelStage
    let shape: KernelDispatchShape
    let sequenceLength: Int
    let hiddenSize: Int
    let headDimension: Int

    init(stage: FusedKernelStage,
         sequenceLength: Int,
         hiddenSize: Int,
         headDimension: Int,
         threadsPerThreadgroup: Int,
         threadgroupsPerGrid: Int) throws {
        guard sequenceLength > 0 else {
            throw KernelDispatchPlanError.invalidDimension("sequenceLength must be positive")
        }
        guard hiddenSize > 0 else {
            throw KernelDispatchPlanError.invalidDimension("hiddenSize must be positive")
        }
        guard headDimension > 0 else {
            throw KernelDispatchPlanError.invalidDimension("headDimension must be positive")
        }
        guard hiddenSize % headDimension == 0 else {
            throw KernelDispatchPlanError.invalidDimension(
                "hiddenSize must be divisible by headDimension")
        }
        self.stage = stage
        self.sequenceLength = sequenceLength
        self.hiddenSize = hiddenSize
        self.headDimension = headDimension
        self.shape = try KernelDispatchShape(
            threadsPerThreadgroup: threadsPerThreadgroup,
            threadgroupsPerGrid: threadgroupsPerGrid)
    }

    var kernelFunctionName: String { stage.rawValue }

    var modelShapeSignature: String {
        "seq=\(sequenceLength);hidden=\(hiddenSize);head=\(headDimension)"
    }
}

enum KernelDispatchPlanError: Error, Equatable {
    case invalidDimension(String)
    case invalidShape(String)
    case overflow(String)
}

extension KernelDispatchPlan {
    static func decode(sequenceLength: Int,
                       hiddenSize: Int,
                       headDimension: Int,
                       threadsPerThreadgroup: Int = 128) throws -> KernelDispatchPlan {
        guard threadsPerThreadgroup > 0 else {
            throw KernelDispatchPlanError.invalidShape("threadsPerThreadgroup must be positive")
        }
        let numerator = sequenceLength.addingReportingOverflow(threadsPerThreadgroup - 1)
        guard !numerator.overflow else {
            throw KernelDispatchPlanError.overflow("dispatch grid numerator")
        }
        let grid = max(1, numerator.partialValue / threadsPerThreadgroup)
        return try KernelDispatchPlan(
            stage: .attentionDecode,
            sequenceLength: sequenceLength,
            hiddenSize: hiddenSize,
            headDimension: headDimension,
            threadsPerThreadgroup: threadsPerThreadgroup,
            threadgroupsPerGrid: grid)
    }
}
