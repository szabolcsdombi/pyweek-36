#version 330 core

vec3 qtransform(vec4 q, vec3 v) {
    return v + 2.0 * cross(cross(v, q.xyz) - q.w * v, q.xyz);
}

layout (std140) uniform Common {
    mat4 mvp;
    vec4 camera_position;
    vec4 light_direction;
};

vec2 vertices[4] = vec2[](
    vec2(-1.0, -1.0),
    vec2(-1.0, 1.0),
    vec2(1.0, -1.0),
    vec2(1.0, 1.0)
);

layout (location = 0) in vec4 in_rotation;
layout (location = 1) in float in_distance;
layout (location = 2) in float in_texture;
layout (location = 3) in float in_alpha;

out vec3 v_texcoord;
out float v_alpha;

void main() {
    v_alpha = in_alpha;
    v_texcoord = vec3(vertices[gl_VertexID] * 0.5 + 0.5, in_texture);
    vec3 vertex = qtransform(in_rotation, vec3(vertices[gl_VertexID] * 100.0, in_distance * 100.0));
    gl_Position = mvp * vec4(camera_position.xyz + vertex, 1.0);
    gl_Position.w = gl_Position.z;
}
