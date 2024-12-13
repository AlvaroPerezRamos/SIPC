import pygame
import pymunk
import sys
import math

# Inicialización de pygame
pygame.init()

# Dimensiones de la pantalla
WIDTH, HEIGHT = 800, 600
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Laberinto con Rotación y Colisiones")

# Colores
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
BLUE = (0, 0, 255)

# Reloj para controlar los FPS
clock = pygame.time.Clock()
FPS = 60

# Clase Ball
class Ball:
    def __init__(self, x, y, radius, color):
        self.x = x
        self.y = y
        self.radius = radius
        self.color = color
        self.angle = 0
        self.speed = 5

    def draw(self, screen):
        pygame.draw.circle(screen, self.color, (int(self.x), int(self.y)), self.radius)

    def move(self, keys):
        if keys[pygame.K_UP]:
            self.y -= self.speed
        if keys[pygame.K_DOWN]:
            self.y += self.speed
        if keys[pygame.K_LEFT]:
            self.x -= self.speed
            self.angle += 5  # Rotación hacia la izquierda
        if keys[pygame.K_RIGHT]:
            self.x += self.speed
            self.angle -= 5  # Rotación hacia la derecha

    def check_collision(self, walls):
        for wall in walls:
            if wall.colliderect(self.get_rect()):
                return True
        return False

    def get_rect(self):
        return pygame.Rect(self.x - self.radius, self.y - self.radius, self.radius * 2, self.radius * 2)

# Clase Wall
class Wall:
    def __init__(self, x, y, width, height):
        self.rect = pygame.Rect(x, y, width, height)

    def draw(self, screen):
        pygame.draw.rect(screen, BLUE, self.rect)

# Crear el laberinto
walls = [
    Wall(100, 100, 600, 20),
    Wall(100, 200, 20, 300),
    Wall(200, 300, 400, 20),
    Wall(700, 100, 20, 400)
]

# Crear la pelota
ball = Ball(150, 150, 15, RED)

# Bucle principal
def main():
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        # Entrada del teclado
        keys = pygame.key.get_pressed()

        # Movimiento de la pelota
        ball.move(keys)

        # Comprobación de colisiones
        if ball.check_collision([wall.rect for wall in walls]):
            print("Colisión detectada")
            ball.velocity = 0

        # Dibujar todo
        screen.fill(WHITE)
        for wall in walls:
            wall.draw(screen)
        ball.draw(screen)

        pygame.display.flip()
        clock.tick(FPS)

if __name__ == "__main__":
    main()
