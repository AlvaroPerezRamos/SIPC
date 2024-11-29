import pygame
import pymunk
import sys
from algMazeGen import *

class Ball:
  def __init__(self, space, disp_w, disp_h):
    self.body = pymunk.Body()
    self.body.position = (disp_w // 2, disp_h // 2)
    self.shape = pymunk.Circle(self.body, 10)
    self.shape.density = 1
    self.shape.elasticity = 1
    space.add(self.body, self.shape)

class Game:
  def __init__(self):
    pygame.init()
    self.fondoColor = (255, 255, 255)
    self.wallColor = (0, 0, 0)

    self.TX = 35
    self.TY = 35

    self.Resolucion = (700, 700)
    self.FPS = 60

    self.COLS = int(self.Resolucion[0] / self.TX)
    self.ROWS = int(self.Resolucion[1] / self.TY)

    self.stack = []
    self.casillas = []
    self.running = True
    self.START = False
    self.END = False

    self.display = pygame.display.set_mode(self.Resolucion)
    self.clock = pygame.time.Clock()

    self.space = pymunk.Space()
    self.space.gravity = (0, 0)

    self.ball = Ball(self.space, self.Resolucion[0], self.Resolucion[1])

    self.crearArrayObjetos()
    self.inicializaParaArrancar()

    
  def crearArrayObjetos(self):
    for i in range(self.COLS):
      for j in range(self.ROWS):
        casilla = Casillas(self, i, j, self.TX, self.TY)
        self.casillas.append(casilla)
      
  def inicializaParaArrancar(self):
    self.actual = self.casillas[0]
    self.actual.visitada = True
    self.stack.append(self.actual)
  
  def abrirCamino(self, actual, elegido):
    lr = actual.x - elegido.x

    if lr == -1:
      actual.paredes[1] = False
      elegido.paredes[3] = False
    elif lr == 1:
      actual.paredes[3] = False
      elegido.paredes[1] = False

    tb = actual.y - elegido.y

    if tb == -1:
      actual.paredes[2] = False
      elegido.paredes[0] = False
    elif tb == 1:
      actual.paredes[0] = False
      elegido.paredes[2] = False


  def update(self):
    pygame.display.set_caption(str(self.clock.get_fps()))
    self.display.fill(self.fondoColor)

    if self.START:
      self.LaberintoGenerandose()

    pygame.display.flip()
    self.clock.tick(self.FPS)

  def check_events(self):
    for event in pygame.event.get():
      if event.type == pygame.QUIT:
        pygame.quit()
        sys.exit()

    tecla = pygame.key.get_pressed()
    if tecla[pygame.K_SPACE]:
      self.START = True

  def dibujarLaberinto(self):
    for casilla in self.casillas:
      casilla.render()

  def LaberintoGenerandose(self):
    if len(self.stack) > 0:
      
      self.dibujarLaberinto()
      self.actual = self.stack.pop()
      elegida = self.actual.checkVecinos()

      if elegida:
        elegida.cursor()
        self.stack.append(self.actual)
        self.abrirCamino(self.actual, elegida)
        self.actual = elegida
        elegida.visitada = True
        self.stack.append(elegida)
      else:
        self.actual.cursor()
    else:
      self.dibujarLaberinto()
      self.END = True


  def run(self):
    while self.running:
      self.check_events()
      self.update()

if __name__ == '__main__':
  Game().run()