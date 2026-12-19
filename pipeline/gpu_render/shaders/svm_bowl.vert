#version 330 core

layout (location = 0) in vec3 aPos;
layout (location = 1) in vec2 aTexCoord;
layout (location = 2) in vec3 aNormal;

out vec2 TexCoord;
out vec3 Normal;
out vec3 LightDir;

uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;

void main()
{
    vec4 worldPos = model * vec4(aPos, 1.0);
    mat3 normalMat = transpose(inverse(mat3(model)));
    Normal = normalize(normalMat * aNormal);
    // Overhead light defined in bowl-local +Z space so it rotates with the vehicle frame
    LightDir = normalize(mat3(model) * vec3(0.0, 0.0, 1.0));

    gl_Position = projection * view * worldPos;
    TexCoord = aTexCoord;
}
