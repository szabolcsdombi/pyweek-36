import sys

import pygame

pygame.init()
pygame.display.set_caption('Galactic Harvesters')
pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
pygame.display.gl_set_attribute(pygame.GL_CONTEXT_FORWARD_COMPATIBLE_FLAG, 1)

if '--no-fullscreen' in sys.argv:
    width, height = pygame.display.get_desktop_sizes()[0]
    pygame.display.set_mode((width * 9 // 10, height * 9 // 10), pygame.OPENGL | pygame.DOUBLEBUF, vsync=True)
else:
    pygame.display.set_mode((0, 0), pygame.OPENGL | pygame.DOUBLEBUF | pygame.FULLSCREEN, vsync=True)

import game

clock = pygame.time.Clock()

while True:
    game.frame()
    clock.tick(60)
