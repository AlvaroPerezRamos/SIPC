import pygame
import pymunk

# Configuración de Pygame
pygame.init()
disp_h = 800
disp_w = 600
display = pygame.display.set_mode((disp_w, disp_h))
clock = pygame.time.Clock()

# Configuración de Pymunk
space = pymunk.Space()
space.gravity = (0, 0)

FPS = 60

# Body y shape de la pelota
body = pymunk.Body()
body.position = (20, 20)
shape = pymunk.Circle(body, 20)
shape.density = 1
shape.elasticity = 0
space.add(body, shape)

# Paredes del tablero (cuerpo estático y formas asociadas)
walls = [
    pymunk.Segment(pymunk.Body(body_type=pymunk.Body.STATIC), (0, 0), (disp_w, 0), 5),
    pymunk.Segment(pymunk.Body(body_type=pymunk.Body.STATIC), (0, disp_h), (disp_w, disp_h), 5),
    pymunk.Segment(pymunk.Body(body_type=pymunk.Body.STATIC), (0, 0), (0, disp_h), 5),
    pymunk.Segment(pymunk.Body(body_type=pymunk.Body.STATIC), (disp_w, 0), (disp_w, disp_h), 5),
]

for wall in walls:
    wall.elasticity = 0
    space.add(wall.body, wall)

# Velocidad del impulso aplicado
impulse_force = 5000

# Loop principal
running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # Detectar teclas presionadas
    keys = pygame.key.get_pressed()
    if keys[pygame.K_UP] or keys[pygame.K_w]:
        body.apply_impulse_at_local_point((0, impulse_force))
    elif keys[pygame.K_DOWN] or keys[pygame.K_s]:
        body.apply_impulse_at_local_point((0, -impulse_force))
    elif keys[pygame.K_LEFT] or keys[pygame.K_a]:
        body.apply_impulse_at_local_point((-impulse_force, 0))
    elif keys[pygame.K_RIGHT] or keys[pygame.K_d]:
        body.apply_impulse_at_local_point((impulse_force, 0))
    else:
        # Si no se pulsa ninguna tecla, detener la pelota
        body.velocity = (0, 0)

    # Dibujar el tablero
    display.fill((255, 255, 255))
    pygame.draw.circle(display, (255, 0, 0), (int(body.position.x), disp_h - int(body.position.y)), int(shape.radius))
    pygame.draw.line(display, (0, 0, 255), (0, disp_h - 5), (disp_w, disp_h - 5), 9)
    pygame.draw.line(display, (0, 0, 255), (0, 4), (disp_w, 4), 9)
    pygame.draw.line(display, (0, 0, 255), (4, 0), (4, disp_h), 9)
    pygame.draw.line(display, (0, 0, 255), (disp_w - 5, 0), (disp_w - 5, disp_h), 9)

    pygame.display.flip()
    clock.tick(FPS)
    space.step(1 / FPS)

pygame.quit()
