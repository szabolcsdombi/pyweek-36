#version 330 core

vec3 qtransform(vec4 q, vec3 v) {
    return v + 2.0 * cross(cross(v, q.xyz) - q.w * v, q.xyz);
}

layout (std140) uniform Common {
    mat4 mvp;
    vec4 camera_position;
    vec4 light_direction;
};

layout (location = 0) in vec3 in_vertex;
layout (location = 1) in int in_material;

layout (location = 2) in vec3 in_position;
layout (location = 3) in vec4 in_rotation;
layout (location = 4) in float in_scale;

flat out int v_material;

void main() {
    v_material = in_material;
    vec3 vertex = in_position + qtransform(in_rotation, in_vertex * in_scale);
    gl_Position = mvp * vec4(vertex, 1.0);
}
