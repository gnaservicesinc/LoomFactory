import Foundation

/// Stable products describe pixel meaning independently from image map tags.
public enum NativeModelProduct: String, Codable, CaseIterable, Sendable {
    case depth, roughness, normal
    case diffuseGenerator = "diffuse-flow-v1"
    case diffuseFlowV2 = "diffuse-flow-v2"
    case diffuseCascadeRefinerV2 = "diffuse-flow-refiner-v2"
    case pbrFlowV2 = "pbr-flow-v2"
    case pbrCascadeRefinerV2 = "pbr-flow-refiner-v2"
    case missingMapsReplacer = "missing-maps-v1"
    case photoRepair = "photo-repair-v1"
    case photoLighting = "photo-lighting-v1"
    public var isPhoto: Bool { self == .photoRepair || self == .photoLighting }
    public var isFlowV2Generator: Bool {
        self == .diffuseFlowV2 || self == .diffuseCascadeRefinerV2
            || self == .pbrFlowV2 || self == .pbrCascadeRefinerV2
    }
    public var isGenerator: Bool { self == .diffuseGenerator || isFlowV2Generator }
    public var isPBRGenerator: Bool { self == .pbrFlowV2 || self == .pbrCascadeRefinerV2 }
    public var isCascadeRefiner: Bool { self == .diffuseCascadeRefinerV2 || self == .pbrCascadeRefinerV2 }
    public var dataChannels: Int { isPBRGenerator ? 8 : 3 }
    public var conditioningChannels: Int { isCascadeRefiner ? dataChannels : 0 }
    public var channels: Int {
        if self == .missingMapsReplacer { return 8 }
        if isPBRGenerator { return 8 }
        return isPhoto || self == .normal || isGenerator ? 3 : 1
    }
    public var inputChannels: Int {
        switch self {
        case .diffuseGenerator, .diffuseFlowV2: 4
        case .diffuseCascadeRefinerV2: 7
        case .pbrFlowV2: 9
        case .pbrCascadeRefinerV2: 17
        case .missingMapsReplacer: 12
        default: 3
        }
    }
    public var inputName: String {
        switch self {
        case .diffuseGenerator, .diffuseFlowV2: "noisy_rgb_time"
        case .diffuseCascadeRefinerV2: "noisy_cond_rgb_time"
        case .pbrFlowV2: "noisy_pbr_time"
        case .pbrCascadeRefinerV2: "noisy_cond_pbr_time"
        case .missingMapsReplacer: "material_maps_and_mask"
        default: "rgb"
        }
    }
    public var outputName: String {
        switch self {
        case .diffuseGenerator, .diffuseFlowV2, .diffuseCascadeRefinerV2, .pbrFlowV2, .pbrCascadeRefinerV2:
            "velocity"
        case .missingMapsReplacer: "completed_maps"
        case .photoRepair, .photoLighting: "enhanced_rgb"
        case .depth, .roughness, .normal: "material_map"
        }
    }
    public var title: String {
        switch self {
        case .diffuseGenerator: "Category diffuse generator"
        case .diffuseFlowV2: "Category diffuse generator (Flow v2)"
        case .diffuseCascadeRefinerV2: "Category diffuse refiner (Flow v2)"
        case .pbrFlowV2: "Category PBR generator (Flow v2)"
        case .pbrCascadeRefinerV2: "Category PBR refiner (Flow v2)"
        case .missingMapsReplacer: "Missing maps replacer"
        case .depth: "Depth"
        case .normal: "Normal"
        case .roughness: "Roughness"
        case .photoRepair: "Photo repair (noise / mild blur)"
        case .photoLighting: "Neutral lighting / exposure"
        }
    }
    public var constructors: [String] {
        switch self {
        case .diffuseGenerator:
            [NativeArchitecture.diffuseFlowIdentifier]
        case .diffuseFlowV2:
            [NativeArchitecture.diffuseFlowUNetV2Identifier, NativeArchitecture.diffuseCascadeBaseV2Identifier,
             NativeArchitecture.diffuseFlowUNetV21Identifier, NativeArchitecture.diffuseCascadeBaseV21Identifier,
             NativeArchitecture.diffuseFlowUNetV22Identifier, NativeArchitecture.diffuseCascadeBaseV22Identifier,
             NativeArchitecture.diffuseFlowUNetV23Identifier, NativeArchitecture.diffuseCascadeBaseV23Identifier,
             NativeArchitecture.diffuseFlowUNetV24Identifier, NativeArchitecture.diffuseCascadeBaseV24Identifier]
        case .diffuseCascadeRefinerV2:
            [NativeArchitecture.diffuseCascadeRefinerV2Identifier, NativeArchitecture.diffuseCascadeRefinerV21Identifier,
             NativeArchitecture.diffuseCascadeRefinerV22Identifier, NativeArchitecture.diffuseCascadeRefinerV23Identifier,
             NativeArchitecture.diffuseCascadeRefinerV24Identifier]
        case .pbrFlowV2:
            [NativeArchitecture.pbrFlowUNetV2Identifier, NativeArchitecture.pbrCascadeBaseV2Identifier,
             NativeArchitecture.pbrFlowUNetV21Identifier, NativeArchitecture.pbrCascadeBaseV21Identifier,
             NativeArchitecture.pbrFlowUNetV22Identifier, NativeArchitecture.pbrCascadeBaseV22Identifier,
             NativeArchitecture.pbrFlowUNetV23Identifier, NativeArchitecture.pbrCascadeBaseV23Identifier,
             NativeArchitecture.pbrFlowUNetV24Identifier, NativeArchitecture.pbrCascadeBaseV24Identifier]
        case .pbrCascadeRefinerV2:
            [NativeArchitecture.pbrCascadeRefinerV2Identifier, NativeArchitecture.pbrCascadeRefinerV21Identifier,
             NativeArchitecture.pbrCascadeRefinerV22Identifier, NativeArchitecture.pbrCascadeRefinerV23Identifier,
             NativeArchitecture.pbrCascadeRefinerV24Identifier]
        case .missingMapsReplacer:
            [NativeArchitecture.missingMapsCompactIdentifier]
        case .photoRepair, .photoLighting:
            [NativeArchitecture.photoCompactIdentifier]
        case .depth, .roughness, .normal:
            NativeArchitectureConstructor.all.filter { !$0.photo && !$0.generator && !$0.missingMaps }.map(\.id)
        }
    }
}

/// Immutable constructors, not an editable or generic graph description.
public struct NativeArchitectureConstructor: Sendable {
    public let id: String
    public let photo: Bool
    public private(set) var generator = false
    public private(set) var missingMaps = false
    public static let all: [Self] = [
        .init(id: NativeArchitecture.diffuseFlowIdentifier, photo: false, generator: true),
        .init(id: NativeArchitecture.diffuseFlowUNetV2Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.diffuseCascadeBaseV2Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.diffuseCascadeRefinerV2Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.pbrFlowUNetV2Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.pbrCascadeBaseV2Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.pbrCascadeRefinerV2Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.diffuseFlowUNetV21Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.diffuseCascadeBaseV21Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.diffuseCascadeRefinerV21Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.pbrFlowUNetV21Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.pbrCascadeBaseV21Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.pbrCascadeRefinerV21Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.diffuseFlowUNetV22Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.diffuseCascadeBaseV22Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.diffuseCascadeRefinerV22Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.pbrFlowUNetV22Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.pbrCascadeBaseV22Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.pbrCascadeRefinerV22Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.diffuseFlowUNetV23Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.diffuseCascadeBaseV23Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.diffuseCascadeRefinerV23Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.pbrFlowUNetV23Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.pbrCascadeBaseV23Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.pbrCascadeRefinerV23Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.diffuseFlowUNetV24Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.diffuseCascadeBaseV24Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.diffuseCascadeRefinerV24Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.pbrFlowUNetV24Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.pbrCascadeBaseV24Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.pbrCascadeRefinerV24Identifier, photo: false, generator: true),
        .init(id: NativeArchitecture.missingMapsCompactIdentifier, photo: false, missingMaps: true),
        .init(id: NativeArchitecture.identifier, photo: false),
        .init(id: NativeArchitecture.residualV2Identifier, photo: false),
        .init(id: NativeArchitecture.pyramidIdentifier, photo: false),
        .init(id: NativeArchitecture.pyramidV2Identifier, photo: false),
        .init(id: NativeArchitecture.compactIdentifier, photo: false),
        .init(id: NativeArchitecture.compactV2Identifier, photo: false),
        .init(id: NativeArchitecture.compactV2SharedIdentifier, photo: false),
        .init(id: NativeArchitecture.photoCompactIdentifier, photo: true)
    ]
}
