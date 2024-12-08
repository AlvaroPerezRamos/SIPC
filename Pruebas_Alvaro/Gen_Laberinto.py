import pygame
import random

# Configuración de Pygame
pygame.init()
ancho, alto = 1600, 800
screen = pygame.display.set_mode((ancho, alto))
clock = pygame.time.Clock()

# Parámetros del laberinto
maze_width, maze_height = 40, 40  # Número de celdas
cell_size = 20  # Tamaño de cada celda
circle_radius = cell_size / 2 - 2  # Radio de la bola
circle_position = [cell_size // 2, cell_size // 2]  # Posición inicial de la bola (centrada en la esquina superior izquierda)

# Generar laberinto
def generate_maze(width, height):
    maze = [[[True, True, True, True] for _ in range(width)] for _ in range(height)]
    visited = [[False for _ in range(width)] for _ in range(height)]

    def carve_passages(x, y):
        visited[y][x] = True
        directions = [(0, -1), (0, 1), (-1, 0), (1, 0)]
        random.shuffle(directions)
        for dx, dy in directions:
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height and not visited[ny][nx]:
                # Eliminar paredes
                if dx == -1:  # Izquierda
                    maze[y][x][3], maze[ny][nx][1] = False, False
                elif dx == 1:  # Derecha
                    maze[y][x][1], maze[ny][nx][3] = False, False
                elif dy == -1:  # Arriba
                    maze[y][x][0], maze[ny][nx][2] = False, False
                elif dy == 1:  # Abajo
                    maze[y][x][2], maze[ny][nx][0] = False, False
                carve_passages(nx, ny)

    carve_passages(0, 0)
    return maze

maze = generate_maze(maze_width, maze_height)

# Dibujar laberinto
def draw_maze(screen, maze, offset_x, offset_y):
    for y, row in enumerate(maze):
        for x, cell in enumerate(row):
            px, py = x * cell_size + offset_x, y * cell_size + offset_y
            if cell[0]:  # Pared superior
                pygame.draw.line(screen, (0, 0, 0), (px, py), (px + cell_size, py), 2)
            if cell[1]:  # Pared derecha
                pygame.draw.line(screen, (0, 0, 0), (px + cell_size, py), (px + cell_size, py + cell_size), 2)
            if cell[2]:  # Pared inferior
                pygame.draw.line(screen, (0, 0, 0), (px, py + cell_size), (px + cell_size, py + cell_size), 2)
            if cell[3]:  # Pared izquierda
                pygame.draw.line(screen, (0, 0, 0), (px, py), (px, py + cell_size), 2)

    # Dibujar el inicio (verde)
    pygame.draw.rect(screen, (0, 255, 0), (offset_x, offset_y, cell_size, cell_size))

    # Dibujar el final (rojo)
    pygame.draw.rect(
        screen,
        (255, 0, 0),
        (offset_x + (maze_width - 1) * cell_size, offset_y + (maze_height - 1) * cell_size, cell_size, cell_size)
    )

# Bucle principal
running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # Calcular el offset para centrar el laberinto
    offset_x = (ancho - maze_width * cell_size) // 2
    offset_y = (alto - maze_height * cell_size) // 2
    

    # Dibujar laberinto
    screen.fill((255, 255, 255))
    draw_maze(screen, maze, offset_x, offset_y)

    # Dibujar la bola
    pygame.draw.circle(screen, (0, 0, 255), [circle_position[0] + offset_x, circle_position[1] + offset_y], circle_radius)

    pygame.display.flip()
    clock.tick(30)

pygame.quit()
