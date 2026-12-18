#version 330 core

layout (std140) uniform Common {
    mat4 mvp;
    vec4 camera_position;
    vec4 light_direction;
};

in vec3 v_vertex;
in vec3 v_normal;
in vec3 v_color;

layout (location = 0) out vec4 out_color;

void main() {
    float lum = dot(light_direction.xyz, normalize(v_normal)) * 0.3 + 0.7;
    out_color = vec4(pow(v_color * lum, vec3(1.0 / 2.2)), 1.0);
}
