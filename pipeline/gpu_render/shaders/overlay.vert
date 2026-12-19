#version 330 core

layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aColor;
layout (location = 2) in vec3 aNormal;

out vec3 vColor;
out vec3 vNormal;
out vec3 vLightDir;

uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;

void main()
{
    gl_Position = projection * view * model * vec4(aPos, 1.0);
    vColor = aColor;
    vNormal = normalize(transpose(inverse(mat3(model))) * aNormal);
    vLightDir = normalize(mat3(model) * vec3(0.3, 0.2, 1.0));
}
