from typing import List
import random
import numpy as np

import pulp
from pulp import LpProblem, LpVariable, LpMinimize, lpSum, LpStatus
from pulp import constants as const

import cvxpy as cp


class ComputationUnit:
    def __init__(self, unit_description_vector, broken_module_vector,
                 occupied_module_vector, occupied_module_interface_vector):
        self.unit_description_vector = unit_description_vector        
        self.broken_module_vector = []
        self.occupied_module_vector = []
        self.occupied_module_interface_vector = []
        self.p = 0.1 #* the probability for alloc/broken/occupied 
                    #* modules and interfaces occupation for testing

        if broken_module_vector:
            self.broken_module_vector = broken_module_vector
        else:            
            for hw_type in self.unit_description_vector:
                # hw_type[0] is the module number of the regarding type                
                self.broken_module_vector.append([1 if random.random() < self.p else 0 
                                                  for _ in range(hw_type[0])])

        if occupied_module_vector:
            self.occupied_module_vector = occupied_module_vector
        else:
            for hw_type in range(len(self.unit_description_vector)):
                self.occupied_module_vector.append([1 if ((random.random() < self.p) 
                                                          and (not self.broken_module_vector[hw_type][i])
                                                          ) else 0 
                                                  for i in range(self.unit_description_vector[hw_type][0])])

        if occupied_module_interface_vector:
            self.occupied_module_interface_vector = occupied_module_interface_vector
        else:
            for hw_type in self.unit_description_vector:
                self.occupied_module_interface_vector.append([1 if ((random.random() < self.p) 
                                                                and hw_type[i+1]) else 0 
                                                                for i in range(len(hw_type) - 1)])
        
        self.occupation_rate = [0] * len(self.unit_description_vector)
        init_unit_alloc_decision = [ [1 if ((random.random() < 0 # self.p
                                             ) and 
                                            hw_type[0]) else 0 for _ in range(hw_type[0])] 
                                        for hw_type in self.unit_description_vector]

        print("testing init unit alloc decision: ", init_unit_alloc_decision)
        self.occupation_rate_calculation(init_unit_alloc_decision)
    
    def occupation_rate_calculation(self, unit_alloc_decision):
        #TODO module alloc decision structure design?        
        self.unit_alloc_decision = unit_alloc_decision

        for i in range(len(self.unit_description_vector)):
            if self.unit_description_vector[i][0]:
                self.occupation_rate[i] = (sum(self.unit_alloc_decision[i]) + 
                                        sum(self.broken_module_vector[i]) + 
                                        sum(self.occupied_module_vector[i])) / self.unit_description_vector[i][0]
            else:
                self.occupation_rate[i] = 0            
        return self.occupation_rate

    def check_module(self):
        print("---------------comp_unit-------------")
        print("unit_description_vector: ", self.unit_description_vector,
              "\nbroken_module_vector: ", self.broken_module_vector,
              "\noccupied_module_vector: ", self.occupied_module_vector,
              "\noccupied_module_interface_vector: ", self.occupied_module_interface_vector,
              "\nunit_alloc_decision: ", self.unit_alloc_decision,
              "\noccupation_rate: ", self.occupation_rate)

class Pulp_OnboardSystemOptProblem:
    def __init__(self, task_set, module_types, interface_types, 
                 computation_unit_description_vector,
                 broken_module_vector = None, occupied_module_vector = None,
                 occupied_module_interface_vector = None, rand_seed = None):
        '''
            - task_set: list of tasks, with each tasks represented as a list with 
                the following structure:
                [n1, n2, ...]
                where, 
                    - n1: index regarding the running module type 
                        (from 0 to len(module_types) - 1)
                    - n2 & subsequent: required interfaces number of the corredponding type
                
            - module_types: list of the names of computation module types, 
                e.g., ["FPGA", "DSP"]

            - interface_types: list of the names of interface types, e.g., ["I2C", "CAN"]

            - computation_unit_description_vector: a list containing lists 
                describing the structure of each computation module. Lists within 
                are ordered corresponding to each computation module types, each 
                composed of a list:
                    [n1, n2, ...]
                    - n1: number of the computation modules to the regarding type;
                    - n2 and subsequent: number of the interfaces to the regarding type 
                        in all within that computation module;

                Based on the example given below, a 
                computation_unit_description_vector could be given by:
                    [[[2, 1, 1], [1, 0, 1]],
                     [[0, 0, 0], [3, 2, 2]]]
                this leads to an on-board system consisting of 2 
                computation units, in which
                    - computation unit 1 contains: 
                        - 2 FPGA modules, with 1 I2C interface, 1 CAN interface;
                        - 1 DSP modules, with 0 I2C interface, 1 CAN interface;
                    - computation unit 2 contains: 
                        - 0 FPGA modules;
                        - 3 DSP modules, with 2 I2C interfaces, 2 CAN interface;

            - broken_module_vector & occupied_module_vector: a list of lists. 
                each list describes the broken/occupation state of the modules
                inside the corresponding computation unit using bool value (0 means not 
                broken/occupation, 1 means broken/occupied). The modules of the same
                hardware type are grouped using a list as an entire element. e.g., for 
                computation unit 1 in the exaplme given above, it has the following lists
                respectively:
                    broken_module_vector: [[1, 0], 0], for FPGA, module 1 is broken, 
                        while others are not
                    occupied_module_vector: [[0, 0], 1], the only 1 DSP module is occupied
            - occupied_module_interface_vector: a list of lists, describing the occupation 
                state regarding the hardware module type
            
            - random_seed: control the reproducibility
        '''
        
        if rand_seed:
            random.seed(rand_seed)

        self.task_set = task_set
        self.module_types = module_types
        self.interface_types = interface_types
        self.task_alloc_decision = {} #! task allocation decision vector
        self.computation_unit: List[ComputationUnit] = []
        
        #* lists of computation unit
        for i in range(len(computation_unit_description_vector)):
            if broken_module_vector:
                broken_vector = broken_module_vector[i]
            else:
                broken_vector = None

            if occupied_module_vector:
                cooupation_vector = occupied_module_vector[i]
            else:
                cooupation_vector = None

            if occupied_module_interface_vector:
                occupied_interface_vector = occupied_module_interface_vector[i]
            else:
                occupied_interface_vector = None

            self.computation_unit.append(ComputationUnit(
                computation_unit_description_vector[i],
                broken_vector,
                cooupation_vector,
                occupied_interface_vector))
        
        self.obj_func_load_balancing()
        self.check_point()

    def obj_func_load_balancing(self):
        self.full_occupation_rate = []
        self.quad_obj_val = 0
        self.sum_obj_val = 0

        comp_unit: ComputationUnit
        for comp_unit in self.computation_unit:
            self.full_occupation_rate += comp_unit.occupation_rate            

        #* compute the quadratic
        self.full_occupation_rate = np.array(self.full_occupation_rate)
        self.quad_obj_val = self.full_occupation_rate.T @ self.full_occupation_rate
        self.sum_obj_val = sum(self.full_occupation_rate)
        return self.quad_obj_val
    
    def pulp_checkpt(self):
        print("---------pulp check point---------")
        print("pulp vars: ", self.task_alloc_decision)
        print("pulp obj func: ", self.pulp_prob)
    
    def pulp_sum_obj(self):
        #todo: want to sum the occupation rate
        #todo: 
        obj_val_list = []
        for task_id in range(len(self.task_set)):
            obj_val_list += [(self.task_alloc_decision[task_id][unit_id][module_type][module_id] + 
                              self.computation_unit[unit_id].broken_module_vector[module_type][module_id] + 
                              self.computation_unit[unit_id].occupied_module_vector[module_type][module_id])
                              /self.computation_unit[unit_id].unit_description_vector[module_type][0]
                             for unit_id in range(len(self.computation_unit))
                             for module_type in range(len(self.computation_unit[unit_id].unit_description_vector))
                             for module_id in range(self.computation_unit[unit_id].unit_description_vector[module_type][0])]
        self.pulp_prob += (lpSum(obj_val_list), f"Sum of occupation")


        # self.pulp_prob += (lpSum([(
        #     self.task_alloc_decision[task_id][] +
            
        #     # comp_unit.unit_alloc_decision[module_type][module_id] + 
        #   comp_unit.broken_module_vector[module_type][module_id] + 
        #   comp_unit.occupied_module_vector[module_type][module_id])
        #  /comp_unit.unit_description_vector[module_type][0]
        #  for comp_unit in self.computation_unit
        #  for module_type in range(len(comp_unit.unit_description_vector))
        #  for module_id in range(comp_unit.unit_description_vector[module_type][0])]), 
        #  'Sum of occupation')
        
        #* check the correctness of the obj func
        # x = sum([(comp_unit.unit_alloc_decision[module_type][module_id] + 
        #   comp_unit.broken_module_vector[module_type][module_id] + 
        #   comp_unit.occupied_module_vector[module_type][module_id])
        #  /comp_unit.unit_description_vector[module_type][0]
        #  for comp_unit in self.computation_unit
        #  for module_type in range(len(comp_unit.unit_description_vector))
        #  for module_id in range(comp_unit.unit_description_vector[module_type][0])])
        # print("sum check for pulp: ", x)
    
    def pulp_opt_problem_solving(self):
        self.pulp_prob.solve(pulp.PULP_CBC_CMD(logPath="pulp_info.log"))        
    
    def pulp_result_printing(self):
        print(f"Status: {LpStatus[self.pulp_prob.status]}")
        for task_id in range(len(self.task_set)):
            for unit_id in range(len(self.computation_unit)):
                for module_type in range(len(self.module_types)):
                    for module_id in range(self.computation_unit[unit_id].unit_description_vector[module_type][0]):
                        if self.task_alloc_decision[task_id][unit_id][module_type][module_id].varValue:
                            print(f"""task {task_id}:
                                  unit {unit_id}, 
                                  module {self.module_types[module_type]},
                                  ID {module_id} -- decision 
                                  {self.task_alloc_decision[task_id][unit_id][module_type][module_id].varValue}""")
        
    def pulp_opt_problem_setup(self):
        #* problem setup
        self.pulp_prob = LpProblem("Min sum of occupation", LpMinimize)
        
        #* create variables
        self.pulp_vars()

        #* create obj func
        self.pulp_sum_obj()

        #* add constraints
        self.pulp_add_constraints()

        #* check the pulp problem settings
        self.pulp_checkpt()
    
    def pulp_vars(self):        
        self.task_alloc_decision = {}
        for task_id in range(len(self.task_set)):
            self.task_alloc_decision[task_id] = []

            for unit_id in range(len(self.computation_unit)):
                unit_alloc_vec = []
                for module_type in range(len(self.computation_unit[unit_id].unit_description_vector)):
                    hw_module_vec = []
                    for module_id in range(self.computation_unit[unit_id].unit_description_vector[module_type][0]):
                        var = LpVariable(f"task_{task_id}_decision_on_unit_{unit_id}_{self.module_types[module_type]}_{module_id}", cat=const.LpBinary)
                        hw_module_vec.append(var)
                    unit_alloc_vec.append(hw_module_vec)

                self.task_alloc_decision[task_id].append(unit_alloc_vec)

    def pulp_add_constraints(self):
        #* C1: bin constraints for module alloc: done by var creation
       
        for task_id in range(len(self.task_set)):
            #* C2: hw type constraints of tasks
            for module_type in range(len(self.module_types)):            
                self.pulp_prob += (
                        lpSum([
                            self.task_alloc_decision[task_id][unit_id][module_type][module_id]
                            for unit_id in range(len(self.computation_unit))
                            for module_id in range(self.computation_unit[unit_id].unit_description_vector[module_type][0])]) 
                            == (self.task_set[task_id][0] == module_type), 
                            f"C2: hw type constraints of tasks for task {task_id}, {self.module_types[module_type]}"
                    )
                
                #* C3: no alloc on occupied/broken modules
                for unit_id in range(len(self.computation_unit)):
                    for module_id in range(self.computation_unit[unit_id].unit_description_vector[module_type][0]):
                        self.pulp_prob += (
                            lpSum([
                                self.computation_unit[unit_id].broken_module_vector[module_type][module_id],
                                self.computation_unit[unit_id].occupied_module_vector[module_type][module_id],
                                self.task_alloc_decision[task_id][unit_id][module_type][module_id]
                            ]) <= 1, 
                            f"""C3: no alloc on occupied/broken modules for
                                 task {task_id}, unit {unit_id}, 
                                 module {self.module_types[module_type]},
                                 ID {module_id}"""
                        )

                    #* C5: interfaces constraints
                    for interface_id in range(len(self.interface_types)):
                        interface_list = [
                                self.task_alloc_decision[task_id][unit_id][module_type][module_id] * 
                                self.task_set[task_id][interface_id+1] for module_id in 
                                range(self.computation_unit[unit_id].unit_description_vector[module_type][0])
                            ] + [self.computation_unit[unit_id].occupied_module_interface_vector[module_type][interface_id]]
                        self.pulp_prob += (
                            lpSum(interface_list)                             
                            <= self.computation_unit[unit_id].unit_description_vector[module_type][interface_id+1],
                            f"""C5: module interfaces constraints
                                task {task_id}, unit {unit_id}, 
                                module {self.module_types[module_type]}, interface {self.interface_types[interface_id]}"""
                        )
   
    def check_point(self):
        print("---------------original check point-----------")
        print("full occupation rate", self.full_occupation_rate,
              "\nquad obj value: ", self.quad_obj_val,
              "\nsum obj value: ", self.sum_obj_val)

        comp_unit: ComputationUnit
        for comp_unit in self.computation_unit:
            comp_unit.check_module()
