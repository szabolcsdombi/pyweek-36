#version 330 core

uniform vec2 screen_size;

vec2 vertices[4] = vec2[](
    vec2(0.0, 0.0),
    vec2(0.0, 1.0),
    vec2(1.0, 0.0),
    vec2(1.0, 1.0)
);

layout (location = 0) in vec2 in_position;
layout (location = 1) in float in_rotation;
layout (location = 2) in vec2 in_size;
layout (location = 3) in vec4 in_texcoords;

out vec2 v_texcoord;

void main() {
    mat2 rotation = mat2(cos(in_rotation), -sin(in_rotation), sin(in_rotation), cos(in_rotation));
    vec2 vertex = in_position + rotation * (in_size * (vertices[gl_VertexID] - 0.5));
    v_texcoord = mix(in_texcoords.xy, in_texcoords.zw, vertices[gl_VertexID]);
    gl_Position = vec4(vertex / screen_size * 2.0 - 1.0, 0.0, 1.0);
}
