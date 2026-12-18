#version 330 core

uniform sampler2DArray Texture;
uniform float alpha;

in vec3 v_texcoord;
in float v_alpha;

layout (location = 0) out vec4 out_color;

void main() {
    out_color = texture(Texture, v_texcoord);
    out_color.a *= v_alpha * alpha;
}
