import pygame
import pymunk
import random

# Configuración de Pygame
pygame.init()
disp_h = 600
disp_w = 800
display = pygame.display.set_mode((disp_w, disp_h))
clock = pygame.time.Clock()

# Configuración de Pymunk
space = pymunk.Space()
space.gravity = (0, 0)

FPS = 60

# Configuración del laberinto
cell_size = 40
maze_w = 20  # Número de celdas en ancho del laberinto
maze_h = 15  # Número de celdas en alto del laberinto
maze_width = maze_w * cell_size
maze_height = maze_h * cell_size

# Crear la pelota (estática)
ball_radius = 10
ball_position = (disp_w // 2, disp_h // 2)  # Siempre en el centro de la pantalla

# Desplazamiento inicial del laberinto
maze_offset_x = 0
maze_offset_y = 0

# Generar un laberinto aleatorio
def generate_maze():
    wall_thickness = 5
    walls = []
    for x in range(maze_w):
        for y in range(maze_h):
            if random.choice([True, False]):  # Generar paredes verticales
                start = (x * cell_size, y * cell_size)
                end = (x * cell_size, (y + 1) * cell_size)
                walls.append((start, end))
            if random.choice([True, False]):  # Generar paredes horizontales
                start = (x * cell_size, y * cell_size)
                end = ((x + 1) * cell_size, y * cell_size)
                walls.append((start, end))
    return walls

# Crear las paredes del laberinto
walls = generate_maze()

# Control del movimiento del laberinto
speed = 10  # Velocidad de desplazamiento
def handle_input():
    global maze_offset_x, maze_offset_y
    keys = pygame.key.get_pressed()
    if keys[pygame.K_UP] or keys[pygame.K_w]:
        maze_offset_y += speed
    if keys[pygame.K_DOWN] or keys[pygame.K_s]:
        maze_offset_y -= speed
    if keys[pygame.K_LEFT] or keys[pygame.K_a]:
        maze_offset_x += speed
    if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
        maze_offset_x -= speed

# Loop principal
running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # Manejo de entrada y actualización
    handle_input()

    # Dibujar en pantalla
    display.fill((255, 255, 255))  # Fondo blanco
    pygame.draw.circle(display, (128, 0, 128), ball_position, ball_radius)  # Pelota estática

    # Dibujar el inicio (verde) y el final (rojo) ajustados al desplazamiento
    start_rect = pygame.Rect(maze_offset_x, maze_offset_y, cell_size, cell_size)
    end_rect = pygame.Rect(
        maze_offset_x + (maze_w - 1) * cell_size,
        maze_offset_y + (maze_h - 1) * cell_size,
        cell_size, cell_size
    )
    pygame.draw.rect(display, (0, 255, 0), start_rect)  # Inicio en verde
    pygame.draw.rect(display, (255, 0, 0), end_rect)  # Final en rojo

    # Dibujar las paredes del laberinto ajustadas al desplazamiento
    for wall in walls:
        start = (wall[0][0] + maze_offset_x, wall[0][1] + maze_offset_y)
        end = (wall[1][0] + maze_offset_x, wall[1][1] + maze_offset_y)
        pygame.draw.line(display, (0, 0, 0), start, end, 5)

    pygame.display.flip()
    clock.tick(FPS)

pygame.quit()
