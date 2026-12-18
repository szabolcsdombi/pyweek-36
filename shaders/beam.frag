#version 330 core

flat in int v_material;

layout (location = 0) out vec4 out_color;

void main() {
    if (v_material == 1) {
        out_color = vec4(1.0, 0.0, 1.0, 1.0);
    } else {
        out_color = vec4(1.0, 1.0, 1.0, 1.0);
    }
}
