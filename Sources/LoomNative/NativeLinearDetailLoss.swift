import MetalPerformanceShadersGraph

extension MPSGraph {
    /// Pure rectified-flow velocity MSE loss without finite-difference terms
    /// that amplify i.i.d. Gaussian noise variance.
    func flowVelocityMSELoss(prediction: MPSGraphTensor, target: MPSGraphTensor) -> MPSGraphTensor {
        let residual = subtraction(prediction, target, name: nil)
        return mean(of: multiplication(residual, residual, name: nil), axes: [0, 1, 2, 3], name: nil)
    }

    /// EDM-preconditioned velocity SNR loss: multiplies velocity MSE by
    /// `((1 - t)^2 + t^2 * sigma_data^2) / sigma_data^2`, which is algebraically
    /// identical to unit-variance `||F(x_in, t) - y_target||^2` across `t in [0, 1]`.
    func flowEDMVelocityMSELoss(input: MPSGraphTensor, prediction: MPSGraphTensor, target: MPSGraphTensor,
                                spatialChannels: Int, sigmaData: Float) -> MPSGraphTensor {
        let shape = input.shape!.map(\.intValue)
        let batch = shape[0], height = shape[2], width = shape[3]
        let timePlane = sliceTensor(input, starts: [0, NSNumber(value: spatialChannels), 0, 0],
                                    ends: [batch, spatialChannels + 1, height, width].map(NSNumber.init(value:)),
                                    strides: [1, 1, 1, 1], name: nil)
        let tScalar = mean(of: timePlane, axes: [2, 3], name: nil)
        let oneMinusT = subtraction(scalar(1), tScalar, name: nil)
        let sigmaSq = Double(sigmaData * sigmaData)
        let denomSq = addition(
            multiplication(oneMinusT, oneMinusT, name: nil),
            scaled(multiplication(tScalar, tScalar, name: nil), sigmaSq),
            name: nil
        )
        let weight = scaled(denomSq, 1.0 / sigmaSq)
        let residual = subtraction(prediction, target, name: nil)
        let squared = multiplication(residual, residual, name: nil)
        return mean(of: multiplication(weight, squared, name: nil), axes: [0, 1, 2, 3], name: nil)
    }

    /// Opt-in squared error for original pixels and signed differences across
    /// short and broad native offsets. No target resampling, normalization or
    /// variance/sharpness reward. Legacy linear-detail-v1 is unchanged.
    func squaredStructureLoss(prediction: MPSGraphTensor, target: MPSGraphTensor) -> MPSGraphTensor {
        let axes: [NSNumber] = [0, 1, 2, 3]
        let shape = prediction.shape!.map(\.intValue)
        let residual = subtraction(prediction, target, name: nil)
        let level = mean(of: multiplication(residual, residual, name: nil), axes: axes, name: nil)
        var terms: [MPSGraphTensor] = []
        for offset in [1, 4, 16, 64] {
            for axis in [2, 3] where shape[axis] > offset {
                var starts = [0, 0, 0, 0], ends = shape
                starts[axis] = offset
                let right = sliceTensor(residual, starts: starts.map(NSNumber.init(value:)),
                    ends: shape.map(NSNumber.init(value:)), strides: [1, 1, 1, 1], name: nil)
                ends[axis] -= offset
                let left = sliceTensor(residual, starts: [0, 0, 0, 0],
                    ends: ends.map(NSNumber.init(value:)), strides: [1, 1, 1, 1], name: nil)
                let delta = subtraction(right, left, name: nil)
                terms.append(mean(of: multiplication(delta, delta, name: nil), axes: axes, name: nil))
            }
        }
        let sum = terms.reduce(scalar(0)) { addition($0, $1, name: nil) }
        return addition(level, scaled(sum, 4 / Double(max(1, terms.count))), name: nil)
    }

    /// The compact model's original linear component and signed-difference
    /// objective. Every term reads original-grid pixels; targets are unchanged.
    func linearDetailLoss(prediction: MPSGraphTensor, target: MPSGraphTensor) -> MPSGraphTensor {
        let axes: [NSNumber] = [0, 1, 2, 3]
        let shape = prediction.shape!.map(\.intValue)
        let residual = subtraction(prediction, target, name: nil)
        let absolute = mean(of: self.absolute(with: residual, name: nil), axes: axes, name: nil)
        var detail = scalar(0)
        func delta(_ value: MPSGraphTensor, axis: Int, offset: Int) -> MPSGraphTensor {
            var starts = [0, 0, 0, 0], ends = shape
            starts[axis] = offset
            let right = sliceTensor(value, starts: starts.map(NSNumber.init(value:)), ends: shape.map(NSNumber.init(value:)), strides: [1, 1, 1, 1], name: nil)
            ends[axis] -= offset
            let left = sliceTensor(value, starts: [0, 0, 0, 0], ends: ends.map(NSNumber.init(value:)), strides: [1, 1, 1, 1], name: nil)
            return subtraction(right, left, name: nil)
        }
        for offset in [1, 2, 4, 8] {
            for axis in [2, 3] where shape[axis] > offset {
                let error = delta(residual, axis: axis, offset: offset)
                let average = mean(of: self.absolute(with: error, name: nil), axes: axes, name: nil)
                detail = addition(detail, scaled(average, 1 / Double(offset)), name: nil)
            }
        }
        return addition(absolute, scaled(detail, 4), name: nil)
    }

    /// Opt-in multi-scale L1 objective for sharp 32-bit material maps:
    /// pixel L1 + weighted axis differences across [1, 2, 4, 8, 16, 32]
    /// + weighted diagonal differences across [1, 2, 4] + optional angular
    /// direction term for OpenGL normal maps. No L2 blurring or sigmoid scaling.
    func sharpDetailLoss(prediction: MPSGraphTensor, target: MPSGraphTensor, mapKind: String) -> MPSGraphTensor {
        let axes: [NSNumber] = [0, 1, 2, 3]
        let shape = prediction.shape!.map(\.intValue)
        let height = shape[2], width = shape[3]
        let residual = subtraction(prediction, target, name: nil)
        let level = mean(of: absolute(with: residual, name: nil), axes: axes, name: nil)

        var axisAccum: MPSGraphTensor?
        var axisWeightSum = 0.0
        for offset in [1, 2, 4, 8, 16, 32] {
            let weight = 1.0 / sqrt(Double(offset))
            for axis in [2, 3] where shape[axis] > offset {
                var starts = [0, 0, 0, 0], ends = shape
                starts[axis] = offset
                let right = sliceTensor(residual, starts: starts.map(NSNumber.init(value:)),
                    ends: shape.map(NSNumber.init(value:)), strides: [1, 1, 1, 1], name: nil)
                ends[axis] -= offset
                let left = sliceTensor(residual, starts: [0, 0, 0, 0],
                    ends: ends.map(NSNumber.init(value:)), strides: [1, 1, 1, 1], name: nil)
                let term = scaled(mean(of: absolute(with: subtraction(right, left, name: nil), name: nil), axes: axes, name: nil), weight)
                axisAccum = axisAccum.map { addition($0, term, name: nil) } ?? term
                axisWeightSum += weight
            }
        }

        var diagAccum: MPSGraphTensor?
        var diagWeightSum = 0.0
        for offset in [1, 2, 4] where height > offset && width > offset {
            let weight = 1.0 / sqrt(Double(offset))
            // Main diagonal (+offset, +offset)
            let mainRight = sliceTensor(residual, starts: [0, 0, NSNumber(value: offset), NSNumber(value: offset)],
                ends: shape.map(NSNumber.init(value:)), strides: [1, 1, 1, 1], name: nil)
            let mainLeft = sliceTensor(residual, starts: [0, 0, 0, 0],
                ends: [NSNumber(value: shape[0]), NSNumber(value: shape[1]), NSNumber(value: height - offset), NSNumber(value: width - offset)],
                strides: [1, 1, 1, 1], name: nil)
            let mainTerm = mean(of: absolute(with: subtraction(mainRight, mainLeft, name: nil), name: nil), axes: axes, name: nil)
            // Anti-diagonal (+offset, -offset)
            let antiRight = sliceTensor(residual, starts: [0, 0, NSNumber(value: offset), 0],
                ends: [NSNumber(value: shape[0]), NSNumber(value: shape[1]), NSNumber(value: height), NSNumber(value: width - offset)],
                strides: [1, 1, 1, 1], name: nil)
            let antiLeft = sliceTensor(residual, starts: [0, 0, 0, NSNumber(value: offset)],
                ends: [NSNumber(value: shape[0]), NSNumber(value: shape[1]), NSNumber(value: height - offset), NSNumber(value: width)],
                strides: [1, 1, 1, 1], name: nil)
            let antiTerm = mean(of: absolute(with: subtraction(antiRight, antiLeft, name: nil), name: nil), axes: axes, name: nil)
            let combined = scaled(addition(mainTerm, antiTerm, name: nil), weight)
            diagAccum = diagAccum.map { addition($0, combined, name: nil) } ?? combined
            diagWeightSum += 2.0 * weight
        }

        var total = level
        if let axisAccum, axisWeightSum > 0 {
            total = addition(total, scaled(axisAccum, 3.0 / axisWeightSum), name: nil)
        }
        if let diagAccum, diagWeightSum > 0 {
            total = addition(total, scaled(diagAccum, 1.5 / diagWeightSum), name: nil)
        }
        if mapKind == "normal" {
            let predicted = normalizedVector(subtraction(scaled(prediction, 2), scalar(1), name: nil))
            let expected = normalizedVector(subtraction(scaled(target, 2), scalar(1), name: nil))
            let dot = reductionSum(with: multiplication(predicted, expected, name: nil), axis: 1, name: nil)
            let angular = mean(of: subtraction(scalar(1), dot, name: nil), axes: axes, name: nil)
            total = addition(total, scaled(angular, 0.5), name: nil)
        }
        return total
    }

    /// Mask-aware multi-map objective for missing-maps replacement.
    /// Input [B, 12, H, W] holds [diffuse(3), normal(3), roughness(1), depth(1), mask(4)].
    /// Prediction/Target [B, 8, H, W] hold the full material map stack.
    /// Missing channels receive weight 1.0; supplied channels receive 0.05 to
    /// preserve consistency without dominating the gradient.
    func missingMapsLoss(input: MPSGraphTensor, prediction: MPSGraphTensor, target: MPSGraphTensor) -> MPSGraphTensor {
        let axes: [NSNumber] = [0, 1, 2, 3]
        let shape = prediction.shape!.map(\.intValue)
        let b = NSNumber(value: shape[0]), h = NSNumber(value: shape[2]), w = NSNumber(value: shape[3])
        func maskPlane(_ channel: Int) -> MPSGraphTensor {
            sliceTensor(input, starts: [0, NSNumber(value: channel), 0, 0],
                        ends: [b, NSNumber(value: channel + 1), h, w],
                        strides: [1, 1, 1, 1], name: nil)
        }
        let hasDiff = maskPlane(8)
        let hasNorm = maskPlane(9)
        let hasRough = maskPlane(10)
        let hasDepth = maskPlane(11)
        let presentMask = concatTensors([hasDiff, hasDiff, hasDiff, hasNorm, hasNorm, hasNorm, hasRough, hasDepth],
                                        dimension: 1, name: nil)
        let missingMask = subtraction(scalar(1), presentMask, name: nil)
        let weightMask = addition(missingMask, scaled(presentMask, 0.05), name: nil)
        let weightDenom = maximum(mean(of: weightMask, axes: axes, name: nil), scalar(1e-4), name: nil)

        let residual = subtraction(prediction, target, name: nil)
        let pixelTerm = division(mean(of: multiplication(absolute(with: residual, name: nil), weightMask, name: nil),
                                      axes: axes, name: nil), weightDenom, name: nil)

        var detailAccum: MPSGraphTensor?
        var detailWeightSum = 0.0
        for offset in [1, 2, 4, 8] {
            let weight = 1.0 / Double(offset)
            for axis in [2, 3] where shape[axis] > offset {
                var starts = [0, 0, 0, 0], ends = shape
                starts[axis] = offset
                let right = sliceTensor(residual, starts: starts.map(NSNumber.init(value:)),
                    ends: shape.map(NSNumber.init(value:)), strides: [1, 1, 1, 1], name: nil)
                ends[axis] -= offset
                let endNums = ends.map(NSNumber.init(value:))
                let left = sliceTensor(residual, starts: [0, 0, 0, 0], ends: endNums, strides: [1, 1, 1, 1], name: nil)
                let wSlice = sliceTensor(weightMask, starts: [0, 0, 0, 0], ends: endNums, strides: [1, 1, 1, 1], name: nil)
                let diff = absolute(with: subtraction(right, left, name: nil), name: nil)
                let term = scaled(division(mean(of: multiplication(diff, wSlice, name: nil), axes: axes, name: nil),
                                           weightDenom, name: nil), weight)
                detailAccum = detailAccum.map { addition($0, term, name: nil) } ?? term
                detailWeightSum += weight
            }
        }

        var total = pixelTerm
        if let detailAccum, detailWeightSum > 0 {
            total = addition(total, scaled(detailAccum, 3.0 / detailWeightSum), name: nil)
        }

        let predNormal = sliceTensor(prediction, starts: [0, 3, 0, 0], ends: [b, 6, h, w], strides: [1, 1, 1, 1], name: nil)
        let targNormal = sliceTensor(target, starts: [0, 3, 0, 0], ends: [b, 6, h, w], strides: [1, 1, 1, 1], name: nil)
        let predicted = normalizedVector(subtraction(scaled(predNormal, 2), scalar(1), name: nil))
        let expected = normalizedVector(subtraction(scaled(targNormal, 2), scalar(1), name: nil))
        let dot = reductionSum(with: multiplication(predicted, expected, name: nil), axis: 1, name: nil)
        let missingNorm = subtraction(scalar(1), hasNorm, name: nil)
        let normDenom = maximum(mean(of: missingNorm, axes: axes, name: nil), scalar(0.125), name: nil)
        let angular = division(mean(of: multiplication(subtraction(scalar(1), dot, name: nil), missingNorm, name: nil),
                                    axes: axes, name: nil), normDenom, name: nil)
        total = addition(total, scaled(angular, 0.5), name: nil)
        return total
    }
}
