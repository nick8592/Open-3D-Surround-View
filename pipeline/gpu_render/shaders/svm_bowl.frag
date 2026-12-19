#version 330 core

out vec4 FragColor;

in vec2 TexCoord;
in vec3 Normal;
in vec3 LightDir;

// Raw fisheye camera textures
uniform sampler2D textureFront;
uniform sampler2D textureBack;
uniform sampler2D textureLeft;
uniform sampler2D textureRight;

// Normalized UV LUTs (sample with GL_NEAREST to prevent invalid-border bleeding)
uniform sampler2D lutFront;
uniform sampler2D lutBack;
uniform sampler2D lutLeft;
uniform sampler2D lutRight;

// Blend weights: R=Front, G=Back, B=Left, A=Right
uniform sampler2D blendMask;

// Per-camera RGB photometric gains solved at stitching time (Front, Back, Left, Right)
uniform vec3 uGain[4];

// Set to 0 for exact photometric comparison against CPU stitched textures
uniform int uEnableLighting;

vec3 sampleCamera(sampler2D camTex, vec2 uv, vec3 gain, inout float weight)
{
    if (weight <= 1e-6 || uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) {
        weight = 0.0;
        return vec3(0.0);
    }
    return texture(camTex, uv).rgb * gain;
}

void main()
{
    vec4 weights = texture(blendMask, TexCoord);
    float wF = weights.r;
    float wB = weights.g;
    float wL = weights.b;
    float wR = weights.a;

    vec3 cF = sampleCamera(textureFront, texture(lutFront, TexCoord).rg, uGain[0], wF);
    vec3 cB = sampleCamera(textureBack, texture(lutBack,  TexCoord).rg, uGain[1], wB);
    vec3 cL = sampleCamera(textureLeft, texture(lutLeft,  TexCoord).rg, uGain[2], wL);
    vec3 cR = sampleCamera(textureRight, texture(lutRight, TexCoord).rg, uGain[3], wR);

    float totalW = wF + wB + wL + wR;
    if (totalW <= 1e-6) {
        discard;
    }

    // Divide by totalW to output non-premultiplied RGB compatible with GL_SRC_ALPHA
    vec3 baseRGB = (cF * wF + cB * wB + cL * wL + cR * wR) / totalW;

    vec3 finalRGB = baseRGB;
    if (uEnableLighting != 0) {
        vec3 norm = normalize(Normal);
        vec3 lightDir = normalize(LightDir);
        float ambient = 0.75;
        float diffuse = max(dot(norm, lightDir), 0.0) * 0.25;
        finalRGB = (ambient + diffuse) * baseRGB;
    }

    FragColor = vec4(clamp(finalRGB, 0.0, 1.0), clamp(totalW, 0.0, 1.0));
}
