#version 330 core

uniform vec2 screen_size;

vec2 vertices[4] = vec2[](
    vec2(0.0, 0.0),
    vec2(0.0, 1.0),
    vec2(1.0, 0.0),
    vec2(1.0, 1.0)
);

layout (location = 0) in vec3 in_attributes;

out vec3 v_texcoord;

void main() {
    vec2 position = in_attributes.xy;
    float texture = in_attributes.z;
    vec2 vertex = position + vertices[gl_VertexID] * 32.0;
    gl_Position = vec4(vertex / screen_size * 2.0 - 1.0, 0.0, 1.0);
    v_texcoord = vec3(vertices[gl_VertexID], texture);
}
