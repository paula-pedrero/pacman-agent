# baseline_team.py
# ---------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


# baseline_team.py
# ---------------
# Licensing Information: Please do not distribute or publish solutions to this
# project. You are free to use and extend these projects for educational
# purposes. The Pacman AI projects were developed at UC Berkeley, primarily by
# John DeNero (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# For more info, see http://inst.eecs.berkeley.edu/~cs188/sp09/pacman.html

import random
import util
import heapq

from collections import deque
from capture_agents import CaptureAgent
from game import Directions
from util import nearest_point


#################
# Team creation #
#################

def create_team(first_index, second_index, is_red,
                first='OffensiveReflexAgent', second='DefensiveReflexAgent', num_training=0):
    """
    This function should return a list of two agents that will form the
    team, initialized using firstIndex and secondIndex as their agent
    index numbers.  isRed is True if the red team is being created, and
    will be False if the blue team is being created.

    As a potentially helpful development aid, this function can take
    additional string-valued keyword arguments ("first" and "second" are
    such arguments in the case of this function), which will come from
    the --redOpts and --blueOpts command-line arguments to capture.py.
    For the nightly contest, however, your team will be created without
    any extra arguments, so you should make sure that the default
    behavior is what you want for the nightly contest.
    """
    return [eval(first)(first_index), eval(second)(second_index)]


##########
# Agents #
##########
class StrategicAgent(CaptureAgent):
    """Risk-aware graph search and adaptive team roles."""
    # Default role; subclasses override this preference
    prefers_attack = False

    def register_initial_state(self, game_state):
        # Initialize the maze-distance calculator provided by CaptureAgent
        super().register_initial_state(game_state)
        self.start = game_state.get_agent_position(self.index)
        walls = game_state.get_walls()
        self.middle = walls.width // 2
        self.graph = {}

        # Every free position is a node in the navigation graph
        for x in range(walls.width):
            for y in range(walls.height):
                if not walls[x][y]:
                    self.graph[(x, y)] = []

        # Connect each node to its free neighbors, storing the move as well
        movements = [(Directions.NORTH, 0, 1), (Directions.SOUTH, 0, -1), (Directions.EAST, 1, 0), (Directions.WEST, -1, 0)]
        for position in self.graph:
            x, y = position
            for action, dx, dy in movements:
                neighbor = (x + dx, y + dy)
                if neighbor in self.graph:
                    self.graph[position].append((neighbor, action))

        # Find home positions from which we can cross into enemy territory
        self.border = []
        for position in self.graph:
            if self.home(position):
                for neighbor, action in self.graph[position]:
                    if not self.home(neighbor):
                        self.border.append(position)
                        break

        # Remember food, recent positions and the age of observations
        self.previous_food = set(self.get_food_you_are_defending(game_state).as_list())
        self.clues = {}
        self.history = deque(maxlen=8)
        self.turn = 0
        self.traps = self.find_dead_ends()
        
    def find_dead_ends(self):
        #Find branches with a single escape route by removing their tips
        neighbor_count = {}
        dead_end_queue = []
        for position in self.graph:
            neighbor_count[position] = len(self.graph[position])
            if neighbor_count[position] <= 1:
                dead_end_queue.append(position)

        escape_neighbor = {}
        removed_positions = set()

        # Removing a tip can turn the next cell into a new tip
        while dead_end_queue:
            position = dead_end_queue.pop(0)
            if position in removed_positions:
                continue
            removed_positions.add(position)

            for neighbor, action in self.graph[position]:
                if neighbor not in removed_positions:
                    # This remaining neighbor is the way out of the branch.
                    escape_neighbor[position] = neighbor
                    neighbor_count[neighbor] -= 1
                    if neighbor_count[neighbor] == 1:
                        dead_end_queue.append(neighbor)
                    break

        # Follow each branch until reaching its surviving junction
        traps = {}
        for position in escape_neighbor:
            exit_position = position
            escape_distance = 0
            while exit_position in escape_neighbor:
                exit_position = escape_neighbor[exit_position]
                escape_distance += 1
            traps[position] = (exit_position, escape_distance)
        return traps
            
    # Determine territory using the team color and the middle column
    def home(self,p):
        return p[0] < self.middle if self.red else p[0] >= self.middle

    # Use actual maze distances rather than ignoring walls
    def distance(self,a,b):
        return self.get_maze_distance(a,b)

    # Distance to the closest candidate; 999 is a fallback for an empty set
    def nearest(self,p,targets):
        return min((self.distance(p,q) for q in targets), default=999)
        
    def update_memory(self, position, defended_food):
        self.history.append(position)
        # Food that existed last turn but is missing now is a clue
        missing_food = self.previous_food - defended_food
        for food_position in missing_food:
            self.clues[food_position] = self.turn
        self.previous_food = defended_food

        # Keep only clues from the last 9 turns that we have not reached
        recent_clues = {}
        for food_position, observed_turn in self.clues.items():
            age = self.turn - observed_turn
            if age <= 9 and food_position != position:
                recent_clues[food_position] = observed_turn
        self.clues = recent_clues
        
    def should_defend(self, position, me, opponents, invaders, teammate, score):
        # Agents already abroad must finish their offensive or return route
        if me.is_pacman:
            return False

        if self.prefers_attack:
            # The attacker can help if its teammate is abroad and an invader is close enough to intercept while we are not scared
            if invaders and teammate is not None:
                if teammate.get_position() is not None and teammate.is_pacman:
                    if me.scared_timer == 0:
                        for enemy in invaders:
                            if self.distance(position, enemy.get_position()) <= 3:
                                return True
            return False

        # The secondary agent protects a lead or responds to signs of invasion
        if invaders or self.clues or score > 0:
            return True
            
        for enemy in opponents:
            if enemy.is_pacman:
                return True
        return False
        
    def choose_action(self, state):
        self.turn += 1
        me = state.get_agent_state(self.index)
        # The graph contains integer grid cells
        position = nearest_point(me.get_position())
        legal_actions = state.get_legal_actions(self.index)
        if not legal_actions:
            return Directions.STOP

        defended_food = set(self.get_food_you_are_defending(state).as_list())
        self.update_memory(position, defended_food)

        # Only use enemy positions that are visible in the current observation
        opponents = []
        invaders = []
        ghosts = []
        for index in self.get_opponents(state):
            enemy = state.get_agent_state(index)
            opponents.append(enemy)
            if enemy.get_position() is not None:
                if enemy.is_pacman:
                    invaders.append(enemy)
                else:
                    ghosts.append((enemy.get_position(), enemy.scared_timer))

        teammate = None
        teammate_position = None
        for index in self.get_team(state):
            if index != self.index:
                teammate = state.get_agent_state(index)
                teammate_position = teammate.get_position()
                break

        food = self.get_food(state).as_list()
        capsules = list(self.get_capsules(state))
        score = self.get_score(state)
        defend = self.should_defend(position, me, opponents, invaders, teammate, score)
        
        if defend:
            targets = self.defense_targets(position, me, invaders, defended_food)
        else:
            targets = self.attack_targets(position, me, food, capsules, ghosts, teammate_position, score)

        costs, first_actions = self.plan_routes(position, legal_actions, ghosts, invaders, me, defend)
        
        # Select the reachable target with the best reward minus route cost
        best_choice = None
        for target, reward in targets.items():
            if target in costs and first_actions[target] is not None:
                value = reward - costs[target]
                choice = (value, target)
                if best_choice is None or choice > best_choice:
                    best_choice = choice
        if best_choice is not None:
            best_value, best_target = best_choice
            return first_actions[best_target]

        # A defender can hold a target if no other reachable goal was selected
        if defend and position in targets and Directions.STOP in legal_actions:
            return Directions.STOP
        return self.fallback_action(position, legal_actions, ghosts, invaders, me, defend)

    def plan_routes(self, start_position, legal_actions, ghosts, invaders, me, defend):
        #find minimum risk-adjusted cost to each cell
        costs = {start_position: 0.0}
        first_actions = {start_position: None}
        frontier = [(0.0, start_position)]
        risk_cache = {}

        while frontier:
            # A priority queue returns the position with the smallest cost
            current_cost, position = heapq.heappop(frontier)
            # A better route may have been inserted since this entry was added
            if current_cost != costs[position]:
                continue

            for neighbor, action in self.graph.get(position, []):
                if position == start_position and action not in legal_actions:
                    continue
                if defend and not self.home(neighbor):
                    continue

                # Risk is constant during this search, calculate it only once
                if neighbor not in risk_cache:
                    risk_cache[neighbor] = self.risk(neighbor, ghosts, invaders, me, defend)
                step_cost = 1 + risk_cache[neighbor]
                if position == start_position:
                    step_cost += 0.45 * self.history.count(neighbor)
                new_cost = current_cost + step_cost

                # Update the route only if it improves the best known cost
                if neighbor not in costs or new_cost < costs[neighbor]:
                    costs[neighbor] = new_cost
                    if position == start_position:
                        first_actions[neighbor] = action
                    else:
                        first_actions[neighbor] = first_actions[position]
                    heapq.heappush(frontier, (new_cost, neighbor))
        return costs, first_actions
        
    def fallback_action(self, position, legal_actions, ghosts, invaders, me, defend):
        # If there is no selected route, choose the least risky legal neighbor
        best_action = legal_actions[0]
        best_risk = float('inf')
        best_visits = float('inf')
        for neighbor, action in self.graph.get(position, []):
            if action not in legal_actions:
                continue
            danger = self.risk(neighbor, ghosts, invaders, me, defend)
            visits = self.history.count(neighbor)
            if danger < best_risk or (danger == best_risk and visits < best_visits):
                best_action = action
                best_risk = danger
                best_visits = visits
        return best_action

    def risk(self, position, ghosts, invaders, me, defend):
        # At home, invaders are dangerous only while our agent is scared
        if self.home(position):
            if me.scared_timer > 0 and invaders:
                invader_positions = []
                for enemy in invaders:
                    invader_positions.append(enemy.get_position())
                distance = self.nearest(position, invader_positions)
                if distance <= 1:
                    return 35
                if distance <= 2:
                    return 8
            return 0

        # A ghost may become dangerous before we reach a distant position
        active_ghosts = []
        for ghost_position, scared_timer in ghosts:
            if scared_timer <= self.distance(position, ghost_position) + 2:
                active_ghosts.append(ghost_position)
        if not active_ghosts:
            return 0

        distance = self.nearest(position, active_ghosts)
        if distance <= 1:
            danger = 60
        elif distance <= 2:
            danger = 18
        elif distance <= 3:
            danger = 6
        elif distance <= 4:
            danger = 1.5
        else:
            danger = 0

        # Extra danger if an enemy can reach a dead end's exit before us
        if position in self.traps:
            exit_position, escape_distance = self.traps[position]
            ghost_distance = self.nearest(exit_position, active_ghosts)
            margin = ghost_distance - escape_distance
            if margin <= 1:
                danger += 12 + 3 * escape_distance
        return danger

    def attack_targets(self, position, me, food, capsules, ghosts, teammate_position, score):
        carrying = me.num_carrying
        home_distance = self.nearest(position, self.border)
        active_ghosts = []
        for ghost_position, scared_timer in ghosts:
            if scared_timer <= 3:
                active_ghosts.append(ghost_position)
        danger_distance = self.nearest(position, active_ghosts)

        # Carry fewer pellets when defenders are close or we have a lead
        if danger_distance <= 4:
            carrying_limit = 3
        elif danger_distance <= 7:
            carrying_limit = 5
        else:
            carrying_limit = 8
        if score > 0:
            carrying_limit = max(2, carrying_limit - 1)
        if len(food) <= 2:
            carrying_limit = 1

        return_home = False
        if me.is_pacman and carrying:
            if carrying >= carrying_limit:
                return_home = True
            elif danger_distance <= 2:
                return_home = True
            elif danger_distance <= 5 and home_distance <= 3:
                return_home = True

        targets = {}
        if return_home:
            for border_position in self.border:
                targets[border_position] = 12.0
            for capsule in capsules:
                if self.distance(position, capsule) <= 2:
                    targets[capsule] = 20.0
            return targets

        # Reward clusters of nearby food, using Manhattan distance
        for food_position in food:
            density = 0
            for other_food in food:
                dx = abs(food_position[0] - other_food[0])
                dy = abs(food_position[1] - other_food[1])
                if dx + dy <= 3:
                    density += 1
            reward = 6 + min(5, density) * 0.5

            # Avoid competing with a teammate already closer to this food
            if teammate_position is not None and not self.home(teammate_position):
                teammate_distance = self.distance(teammate_position, food_position)
                my_distance = self.distance(position, food_position)
                if teammate_distance + 2 < my_distance:
                    reward -= 3
            targets[food_position] = reward

        for capsule in capsules:
            if danger_distance <= 8:
                targets[capsule] = 13
            else:
                targets[capsule] = 5

        # Returning home is also an option before reaching the carrying limit
        if me.is_pacman and carrying:
            for border_position in self.border:
                targets[border_position] = 2 + 1.1 * carrying
        if not targets:
            for border_position in self.border:
                targets[border_position] = 0
        return targets

    def defense_targets(self, position, me, invaders, defended_food):
        targets = {}
        for enemy in invaders:
            enemy_position = nearest_point(enemy.get_position())
            if me.scared_timer > 0:
                # While scared, prefer border positions about four steps away
                for border_position in self.border:
                    distance = self.distance(border_position, enemy_position)
                    reward = 8 - abs(distance - 4)
                    targets[border_position] = max(targets.get(border_position, -999), reward)
                continue

            # Chase invaders carrying more food, or intercept them at the border
            reward = 16 + 2 * enemy.num_carrying
            targets[enemy_position] = max(targets.get(enemy_position, -999), reward)
            for border_position in self.border:
                enemy_distance = self.distance(enemy_position, border_position)
                my_distance = self.distance(position, border_position)
                if my_distance <= enemy_distance and enemy_distance <= 7:
                    reward = 20 + 2 * enemy.num_carrying - enemy_distance
                    targets[border_position] = max(targets.get(border_position, -999), reward)
        if targets:
            return targets

        # Investigate recent thefts when no invader is visible
        if self.clues:
            for food_position, observed_turn in self.clues.items():
                age = self.turn - observed_turn
                targets[food_position] = 12 - 1.0 * age
            return targets

        # Patrol crossings near many of the pellets we must protect
        for border_position in self.border:
            nearby_food = 0
            for food_position in defended_food:
                if self.distance(border_position, food_position) <= 5:
                    nearby_food += 1
            targets[border_position] = min(nearby_food, 10) * 0.6
        if not targets:
            targets[self.start] = 0
        return targets


# Two distinct agent classes share the same planning implementation
# The prefers_attack flag sets a preferred role, not an exclusive role
class OffensiveReflexAgent(StrategicAgent):
    prefers_attack = True

class DefensiveReflexAgent(StrategicAgent):
    prefers_attack = False
