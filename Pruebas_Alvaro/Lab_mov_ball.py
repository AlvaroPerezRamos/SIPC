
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

# Crear la pelota
ball_radius = 10
ball_body = pymunk.Body()
ball_body.position = (50, 50)  # Posición inicial
ball_shape = pymunk.Circle(ball_body, ball_radius)
ball_shape.density = 1
ball_shape.elasticity = 0.9
space.add(ball_body, ball_shape)

# Función para generar un laberinto aleatorio
def generate_maze():
    wall_thickness = 5
    cell_size = 40
    maze_w = disp_w // cell_size
    maze_h = disp_h // cell_size

    walls = []
    for x in range(maze_w):
        for y in range(maze_h):
            if random.choice([True, False]):  # Generar paredes verticales
                start = (x * cell_size, y * cell_size)
                end = (x * cell_size, (y + 1) * cell_size)
                wall_body = pymunk.Body(body_type=pymunk.Body.STATIC)
                wall_shape = pymunk.Segment(wall_body, start, end, wall_thickness)
                wall_shape.elasticity = 1
                walls.append(wall_shape)
                space.add(wall_body, wall_shape)
            if random.choice([True, False]):  # Generar paredes horizontales
                start = (x * cell_size, y * cell_size)
                end = ((x + 1) * cell_size, y * cell_size)
                wall_body = pymunk.Body(body_type=pymunk.Body.STATIC)
                wall_shape = pymunk.Segment(wall_body, start, end, wall_thickness)
                wall_shape.elasticity = 1
                walls.append(wall_shape)
                space.add(wall_body, wall_shape)
    return walls

# Crear las paredes del laberinto
walls = generate_maze()

# Control de movimiento de la pelota
speed = 200
def handle_input():
    keys = pygame.key.get_pressed()
    velocity = [0, 0]
    if keys[pygame.K_UP] or keys[pygame.K_w]:
        velocity[1] -= speed
    if keys[pygame.K_DOWN] or keys[pygame.K_s]:
        velocity[1] += speed
    if keys[pygame.K_LEFT] or keys[pygame.K_a]:
        velocity[0] -= speed
    if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
        velocity[0] += speed
    ball_body.velocity = velocity

# Body y shape del suelo
segment_body = pymunk.Body(body_type=pymunk.Body.STATIC)
segment_shape = pymunk.Segment(segment_body, (0,0),(disp_w,0),5)
segment_shape.elasticity = 1
space.add(segment_body, segment_shape)

segment_body2 = pymunk.Body(body_type=pymunk.Body.STATIC)
segment_shape2 = pymunk.Segment(segment_body2, (0,disp_h),(disp_w,disp_h),5)
segment_shape2.elasticity = 1
space.add(segment_body2, segment_shape2)

segment_body3 = pymunk.Body(body_type=pymunk.Body.STATIC)
segment_shape3 = pymunk.Segment(segment_body3, (0,0),(0,disp_h),5)
segment_shape3.elasticity = 1
space.add(segment_body3, segment_shape3)

segment_body4 = pymunk.Body(body_type=pymunk.Body.STATIC)
segment_shape4 = pymunk.Segment(segment_body4, (disp_w,0),(disp_w,disp_h),5)
segment_shape4.elasticity = 1
space.add(segment_body4, segment_shape4)

# Loop principal
running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # Manejo de entrada y actualización de física
    handle_input()
    space.step(1 / FPS)

    # Dibujar en pantalla
    display.fill((255, 255, 255))  # Fondo blanco
    pygame.draw.rect(display, (0, 255, 0), (0, 0, 40, 40))
    pygame.draw.rect(display, (255, 0, 0), (disp_w - 40, disp_h - 40, 40, 40))
    pygame.draw.line(display, (0,0,0),(0,disp_h-5),(disp_w,disp_h-5),9) # base
    pygame.draw.line(display, (0,0,0),(0,4),(disp_w,4),9) # techo
    pygame.draw.line(display, (0,0,0),(4,0),(4,disp_h),9) # izquierda
    pygame.draw.line(display, (0,0,0),(disp_w-5,0),(disp_w-5,disp_h),9) # derecha

    pygame.draw.circle(display, (0, 0, 255), (int(ball_body.position.x), int(ball_body.position.y)), ball_radius)

    for wall in walls:
        pygame.draw.line(
            display, (0, 0, 0),
            (int(wall.a.x), int(wall.a.y)),
            (int(wall.b.x), int(wall.b.y)),
            5
        )
    
    # inicio en verde final en rojo
    pygame.display.flip()
    clock.tick(FPS)

pygame.quit()
