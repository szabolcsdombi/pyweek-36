#version 330 core

in vec3 v_texcoord;

uniform sampler2DArray Texture;

layout (location = 0) out vec4 out_color;

void main() {
    out_color = texture(Texture, v_texcoord);
}
