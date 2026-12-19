#version 330 core

out vec4 FragColor;

in vec3 vColor;
in vec3 vNormal;
in vec3 vLightDir;

uniform int uLit;

void main()
{
    vec3 col = vColor;
    if (uLit != 0) {
        float diff = max(dot(normalize(vNormal), normalize(vLightDir)), 0.0);
        col = (0.45 + 0.55 * diff) * vColor;
    }
    FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
