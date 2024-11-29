import pygame
import random

class Casillas:
  def __init__(self, game, x, y, TX, TY):
    self.game = game
    self.x = x
    self.y = y
    self.TX = TX
    self.TY = TY

    self.corners = [
      (x * TX, y * TY), 
      ((x + 1) * TX, y * TY), 
      ((x + 1) * TX, (y + 1) * TY), 
      (x * TX, (y + 1) * TY)
    ]
    self.walls = [True, True, True, True]
    self.visitada = False

  def render(self):
    if self.visitada:
      pintaVisitada = pygame.draw.rect(self.game.display, self.game.fondoColor, 
                                       (self.x * self.TX, self.y * self.TY, self.TX, self.TY))
    for i in range(len(self.walls)):
      if self.walls[i]:
        self.drawLine(self.corners[i][0], self.corners[i][1], 
                      self.corners[(i + 1)][0], self.corners[(i + 1)][1])
        
  
  def drawLine(self, x1, y1, x2, y2):
    lineaBorde = pygame.draw.line(self.game.display, self.game.wallColor, (x1, y1), (x2, y2))

  def checkVecinos(self, grid):
    x = self.x
    y = self.y
    
    posVecinos = [
      (x, y - 1),
      (x + 1, y),
      (x, y + 1),
      (x - 1, y)
    ]

    vecinos = []

    for i in range(len(posVecinos)):
      checkIndex = self.index(posVecinos[i][0], posVecinos[i][1])

      if checkIndex != None:
        vecinosBajoCheqeuo = self.game.casillas[checkIndex]

        if not vecinosBajoCheqeuo.visitada:
          vecinos.append(vecinosBajoCheqeuo)
    
    if len(vecinos) > 0:
      num_random = random.randrange(len(vecinos))
      return vecinos[num_random]
    
    return None
  
  def index(self, x, y):
    if x < 0 or y < 0 or x > self.game.COLS - 1 or y > self.game.ROWS - 1:
      return None
    return x + y * self.game.COLS
  
  def cursor(self):
    pintarCursor = pygame.draw.rect(self.game.display, self.game.fondoColor, 
                                    (self.x * self.TX, self.y * self.TY, self.TX, self.TY))