import pygame
import pymunk
import math

# Configuración de Pygame
pygame.init()
screen = pygame.display.set_mode((800, 800))  # Tamaño de pantalla 800x800
clock = pygame.time.Clock()
disp_h = 800  # Altura de la pantalla
disp_w = 800  # Ancho de la pantalla

# Parámetros del cuadrado de líneas
square_size = 600
half_size = square_size // 2  # Mitad del tamaño del cuadrado
center_position = (400, 400)  # Posición fija en el centro de la pantalla
rotation_angle = 0  # Ángulo inicial del cuadrado

# Configuración de Pymunk
space = pymunk.Space()
space.gravity = (100,-500)

# Parámetros del círculo
circle_radius = 20

body = pymunk.Body()
body.position = (400,400)
body.velocity = 0,0
shape = pymunk.Circle(body, circle_radius) 
shape.density = 1 # Con la densidad, y a través del radio, pymunk calcula la masa
shape.elasticity = 1
space.add(body,shape)

# --------------------------------------------------------------
# Función para verificar colisión con las paredes
def check_collision(circle_pos, square_vertices, radius):
    # Convertir el cuadrado a segmentos de línea
    edges = [
        (square_vertices[0], square_vertices[1]),  # Línea superior
        (square_vertices[1], square_vertices[2]),  # Línea derecha
        (square_vertices[2], square_vertices[3]),  # Línea inferior
        (square_vertices[3], square_vertices[0])   # Línea izquierda
    ]
    for edge in edges:
        p1, p2 = edge
        # Calcular la distancia mínima entre el círculo y el segmento
        distance = point_to_segment_distance(circle_pos, p1, p2)
        if distance <= radius:
            return edge  # Retornar la pared con la que colisiona
    return None

def point_to_segment_distance(point, p1, p2):
    # Distancia de un punto a un segmento
    px, py = point
    x1, y1 = p1
    x2, y2 = p2
    line_mag = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
    if line_mag == 0:
        return math.sqrt((px - x1)**2 + (py - y1)**2)
    u = ((px - x1) * (x2 - x1) + (py - y1) * (y2 - y1)) / line_mag**2
    u = max(0, min(1, u))
    ix = x1 + u * (x2 - x1)
    iy = y1 + u * (y2 - y1)
    return math.sqrt((px - ix)**2 + (py - iy)**2)

# --------------------------------------------------------------
# Bucle principal
running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # Capturar teclas presionadas
    keys = pygame.key.get_pressed()
    if keys[pygame.K_LEFT]:
        rotation_angle -= 0.05  # Rotar a la izquierda
    if keys[pygame.K_RIGHT]:
        rotation_angle += 0.05  # Rotar a la derecha

    # Calcular los vértices transformados del cuadrado
    vertices = [
        (-half_size, -half_size),  # Esquina superior izquierda
        (half_size, -half_size),  # Esquina superior derecha
        (half_size, half_size),   # Esquina inferior derecha
        (-half_size, half_size)   # Esquina inferior izquierda
    ]
    transformed_vertices = [
        (
            int(center_position[0] + v[0] * math.cos(rotation_angle) - v[1] * math.sin(rotation_angle)),
            int(center_position[1] + v[0] * math.sin(rotation_angle) + v[1] * math.cos(rotation_angle))
        )
        for v in vertices
    ]

    # Detectar colisiones del círculo con las paredes
    collision_edge = check_collision(body.position, transformed_vertices, circle_radius)
    if collision_edge:
        # Invertir la dirección del círculo dependiendo de la colisión
        p1, p2 = collision_edge
        normal = (p2[1] - p1[1], p1[0] - p2[0])  # Vector normal
        normal_mag = math.sqrt(normal[0]**2 + normal[1]**2)
        normal = (normal[0] / normal_mag, normal[1] / normal_mag)  # Normalizar

        body.velocity = (body.velocity[0] - 2 * (body.velocity[0] * normal[0] + body.velocity[1] * normal[1]) * normal[0],
                         body.velocity[1] - 2 * (body.velocity[0] * normal[0] + body.velocity[1] * normal[1]) * normal[1])

    # Dibujar todo en la pantalla
    screen.fill((255, 255, 255))  # Fondo blanco

    # Dibujar el cuadrado
    for i in range(4):
        pygame.draw.line(screen, (0, 0, 0), transformed_vertices[i], transformed_vertices[(i+1)%4], 3)

    # Dibujar el círculo
    pygame.draw.circle(screen, (255,0,0), (int(body.position.x), disp_h - int(body.position.y)), int(shape.radius))

    pygame.display.flip()
    clock.tick(60)

pygame.quit()
