import Foundation

/// Stable products describe pixel meaning independently from image map tags.
public enum NativeModelProduct: String, Codable, CaseIterable, Sendable {
    case depth, roughness, normal
    case diffuseGenerator = "diffuse-flow-v1"
    case missingMapsReplacer = "missing-maps-v1"
    case photoRepair = "photo-repair-v1"
    case photoLighting = "photo-lighting-v1"
    public var isPhoto: Bool { self == .photoRepair || self == .photoLighting }
    public var channels: Int {
        if self == .missingMapsReplacer { return 8 }
        return isPhoto || self == .normal || self == .diffuseGenerator ? 3 : 1
    }
    public var inputChannels: Int {
        switch self {
        case .diffuseGenerator: 4
        case .missingMapsReplacer: 12
        default: 3
        }
    }
    public var inputName: String {
        switch self {
        case .diffuseGenerator: "noisy_rgb_time"
        case .missingMapsReplacer: "material_maps_and_mask"
        default: "rgb"
        }
    }
    public var outputName: String {
        switch self {
        case .diffuseGenerator: "velocity"
        case .missingMapsReplacer: "completed_maps"
        case .photoRepair, .photoLighting: "enhanced_rgb"
        case .depth, .roughness, .normal: "material_map"
        }
    }
    public var title: String {
        switch self {
        case .diffuseGenerator: "Category diffuse generator"
        case .missingMapsReplacer: "Missing maps replacer"
        case .depth: "Depth"
        case .normal: "Normal"
        case .roughness: "Roughness"
        case .photoRepair: "Photo repair (noise / mild blur)"
        case .photoLighting: "Neutral lighting / exposure"
        }
    }
    public var constructors: [String] {
        if self == .diffuseGenerator { return NativeArchitectureConstructor.all.filter(\.generator).map(\.id) }
        if self == .missingMapsReplacer { return NativeArchitectureConstructor.all.filter(\.missingMaps).map(\.id) }
        return NativeArchitectureConstructor.all.filter { $0.photo == isPhoto && !$0.generator && !$0.missingMaps }.map(\.id)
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
