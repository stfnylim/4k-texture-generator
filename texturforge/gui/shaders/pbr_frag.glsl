#version 410 core
out vec4 FragColor;
in vec3 WorldPos;
in vec2 TexCoords;
in mat3 TBN;
uniform sampler2D diffuseMap;
uniform sampler2D normalMap;
uniform sampler2D roughnessMap;
uniform sampler2D displacementMap;
uniform sampler2D aoMap;
uniform vec3 camPos;
uniform vec3 lightPos;
uniform vec3 lightColor;
uniform vec3 ambientColor;
uniform bool useNormalMap;
uniform bool useDisplacement;
uniform bool useAO;
uniform float displacementScale;
uniform int parallaxLayers;
const float PI = 3.14159265359;

vec2 parallaxOcclusionMapping(vec2 uv, vec3 viewDirTangent) {
    if (!useDisplacement) return uv;
    float numLayers = mix(float(parallaxLayers), float(parallaxLayers / 2), abs(viewDirTangent.z));
    float layerDepth = 1.0 / numLayers;
    float currentLayerDepth = 0.0;
    vec2 deltaUV = viewDirTangent.xy / max(viewDirTangent.z, 0.05) * displacementScale / numLayers;

    vec2 currentUV = uv;
    float currentDepth = 1.0 - texture(displacementMap, currentUV).r;

    for (int i = 0; i < 64; i++) {
        if (currentLayerDepth >= currentDepth) break;
        currentUV -= deltaUV;
        currentDepth = 1.0 - texture(displacementMap, currentUV).r;
        currentLayerDepth += layerDepth;
    }

    vec2 prevUV = currentUV + deltaUV;
    float afterDepth = currentDepth - currentLayerDepth;
    float beforeDepth = (1.0 - texture(displacementMap, prevUV).r) - currentLayerDepth + layerDepth;
    float weight = afterDepth / (afterDepth - beforeDepth);
    return mix(currentUV, prevUV, clamp(weight, 0.0, 1.0));
}

float distributionGGX(vec3 N, vec3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float NdotH2 = NdotH * NdotH;
    float denom = NdotH2 * (a2 - 1.0) + 1.0;
    return a2 / (PI * denom * denom);
}

float geometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / (NdotV * (1.0 - k) + k);
}

float geometrySmith(vec3 N, vec3 V, vec3 L, float roughness) {
    return geometrySchlickGGX(max(dot(N, V), 0.0), roughness) *
           geometrySchlickGGX(max(dot(N, L), 0.0), roughness);
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

void main() {
    vec3 viewDir = normalize(camPos - WorldPos);
    vec3 viewDirTangent = normalize(transpose(TBN) * viewDir);
    vec2 uv = parallaxOcclusionMapping(TexCoords, viewDirTangent);

    vec3 albedo = pow(texture(diffuseMap, uv).rgb, vec3(2.2));
    float roughness = texture(roughnessMap, uv).r;
    float ao = useAO ? texture(aoMap, uv).r : 1.0;

    vec3 N;
    if (useNormalMap) {
        vec3 normalTangent = texture(normalMap, uv).rgb * 2.0 - 1.0;
        N = normalize(TBN * normalTangent);
    } else {
        N = normalize(TBN[2]);
    }

    vec3 V = viewDir;
    vec3 L = normalize(lightPos - WorldPos);
    vec3 H = normalize(V + L);

    float distance = length(lightPos - WorldPos);
    float attenuation = 1.0 / (distance * distance);
    vec3 radiance = lightColor * attenuation;

    vec3 F0 = vec3(0.04);
    float D = distributionGGX(N, H, roughness);
    float G = geometrySmith(N, V, L, roughness);
    vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);

    vec3 kD = vec3(1.0) - F;
    float NdotL = max(dot(N, L), 0.0);
    vec3 numerator = D * G * F;
    float denominator = 4.0 * max(dot(N, V), 0.0) * NdotL + 0.0001;
    vec3 specular = numerator / denominator;

    vec3 Lo = (kD * albedo / PI + specular) * radiance * NdotL;
    vec3 ambient = ambientColor * albedo * ao;
    vec3 color = ambient + Lo;

    color = color * (2.51 * color + 0.03) / (color * (2.43 * color + 0.59) + 0.14);
    color = pow(clamp(color, 0.0, 1.0), vec3(1.0 / 2.2));

    FragColor = vec4(color, 1.0);
}
