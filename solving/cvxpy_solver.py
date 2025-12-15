import cvxpy as cp
import time

import random
import numpy as np
from scipy.linalg import block_diag

class Cvx_OnboardSystemOptProblem:
    def __init__(self, task_set, module_types, interface_types, 
                 computation_unit_description_vector,
                 broken_vector = None, occupied_vector = None,
                 occupied_interface_vector = None, 
                 rand_seed = None, random_p = None):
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

            - broken_vector & occupied_vector: a list of lists. 
                each list describes the broken/occupation state of the modules
                inside the corresponding computation unit using bool value (0 means not 
                broken/occupation, 1 means broken/occupied). The modules of the same
                hardware type are grouped using a list as an entire element. e.g., for 
                computation unit 1 in the exaplme given above, it has the following lists
                respectively:
                    broken_vector: [[1, 0], 0], for FPGA, module 1 is broken, 
                        while others are not
                    occupied_vector: [[0, 0], 1], the only 1 DSP module is occupied
            - occupied_interface_vector: a list of lists, describing the occupation 
                state regarding the hardware module type
            
            - random_seed: control the reproducibility

            - random_p: the random probability of modules being broken/occupied
        '''
        
        if rand_seed:
            random.seed(rand_seed)
            np.random.seed(rand_seed)
        
        if random_p != None:
            self.p = random_p
        else:
            self.p = 0.1

        self.task_set = task_set
        self.task_num = len(task_set)
        self.module_types = module_types
        self.interface_types = interface_types
        self.system_units = computation_unit_description_vector

        self.task_alloc_decision = None #! task allocation decision vector

        self.acquire_dim_and_interface()
            
        self.generate_broken_and_occupied_and_interfaces(broken_vector, 
                                                         occupied_vector, 
                                                         occupied_interface_vector)

        # self.check_point() # * could be open

    def greedy_allocation(self):        
        self.greedy_alloc_decision = np.zeros(self.task_alloc_decision.shape)
        self.greedy_alloc_decision_info = {}
        self.greedy_status = "feasible"
        task_id = -1

        for comp_task in self.task_set:
            task_id += 1
            current_alloc = 0
            selector_dim = 0
            interface_dim = 0
            unit_id = -1
            for comp_unit in self.system_units:
                unit_id += 1
                if current_alloc:
                    break
                else:
                    for module_type in range(len(comp_unit)):
                        if current_alloc:
                            break
                        else:
                            if module_type == comp_task[0]:
                                interface_applicable = 1
                                for interface_type in range(len(self.interface_types)): #* check interface
                                    current_interface_decision = \
                                        self.greedy_alloc_decision @ self.task_interface_request_matrix[self.interface_types[interface_type]] \
                                        @ np.ones([self.task_num, 1])  
                                    if (current_interface_decision[interface_dim] 
                                        + self.occupied_interface[self.interface_types[interface_type]][interface_dim]
                                        + comp_task[interface_type + 1]
                                        > self.interface_num_vector[self.interface_types[interface_type]][interface_dim]
                                    ):
                                        interface_applicable = 0
                                        break

                                if interface_applicable:
                                    for module_id in range(comp_unit[module_type][0]):
                                        current_alloc_full_decision = self.greedy_alloc_decision @ np.ones([self.task_num, 1])                                    
                                        if ((not self.broken_vector[selector_dim + module_id]) #* module not broken
                                            and (not self.occupied_vector[selector_dim + module_id]) #* module not occupied     
                                            and (not current_alloc_full_decision[selector_dim + module_id]) #* not alloc to others
                                        ): 
                                            self.greedy_alloc_decision[selector_dim + module_id][task_id] = 1
                                            current_alloc = 1
                                            self.greedy_alloc_decision_info[task_id] = {
                                                "state": "Success",
                                                "alloc unit": unit_id,
                                                "module type": module_type,
                                                "module id": module_id
                                            }
                                            break
                                    
                        selector_dim += comp_unit[module_type][0]
                        interface_dim += 1
            if not current_alloc:
                self.greedy_alloc_decision_info[task_id] = {"state": "Failed"}
                self.greedy_status = "infeasible"

    def greedy_problem(self):
        start_time = time.time()
        self.greedy_allocation()
        self.greedy_time = time.time() - start_time
        self.greedy_load_balancing_state = self.system_occupied_coef_matrix @ (self.greedy_alloc_decision 
                                                                  @ np.ones(self.task_num) 
                               + self.broken_vector + self.occupied_vector)
        
        self.greedy_load_balancing_value = self.greedy_load_balancing_state @ self.greedy_load_balancing_state
        print(f"""
                +++++++++++greedy solution+++++++++++
                Greedy Status: {self.greedy_status}    
                Greedy Optimal Value: {self.greedy_load_balancing_value}
                Greedy Load Balancing State: {self.greedy_load_balancing_state}
                Greedy Solution Time: {self.greedy_time}
               """)
        # Greedy Detailed INFO: {self.greedy_alloc_decision_info}
        # Greedy Solution: {self.greedy_alloc_decision}
        
    def cvx_problem(self, verbose=False):
        self.cvx_create_vars()
        self.cvx_create_obj()
        self.cvx_set_constraints()
        self.cvx_prob = cp.Problem(self.cvx_obj, self.cvx_constraints)
        # self.cvx_check()

        start_time = time.time()        
        self.cvx_prob.solve(verbose=verbose)
        self.cvx_time = time.time() - start_time

        self.cvx_load_balancing_value = self.cvx_prob.value

        self.cvx_load_balancing_state = (
            self.system_occupied_coef_matrix @ (self.task_alloc_decision.value @ np.ones(self.task_num) 
                            + self.broken_vector + self.occupied_vector)
        ) if np.array(self.task_alloc_decision.value).any() else None

        print(f"""
                ============CVX Solution==========
                CVX Status: {self.cvx_prob.status}
                CVX Optimal Value: {self.cvx_load_balancing_value}
                CVX Load Balancing State: {self.cvx_load_balancing_state}
                CVX Time Elapsed: {self.cvx_time}
               """)
        # CVX Minimizer: {self.task_alloc_decision.value}
    
    def return_greedy_graph_info(self):
        return {
            "computing_time": self.greedy_time,
            "value": self.greedy_load_balancing_value,
            "state": self.greedy_load_balancing_state,
            "status": self.greedy_status
        }
    
    def return_cvx_graph_info(self):
        return {
            "computing_time": self.cvx_time,
            "value": self.cvx_load_balancing_value,
            "state": self.cvx_load_balancing_state,
            "status": self.cvx_prob.status
        }
    
    def acquire_dim_and_interface(self):
        self.system_dim = 0
        self.unit_dim_vector = []
        self.modules = []
        self.interface_num_vector = {}
        
        for interface_type in self.interface_types:
            self.interface_num_vector[interface_type] = []

        for comp_unit in (self.system_units):
            for module_type in comp_unit:
                self.unit_dim_vector.append(module_type[0])
                self.system_dim += module_type[0] if module_type[0] else 1
                self.modules += ([1] * module_type[0]) if module_type[0] else [0]
                for i in range(len(module_type) - 1):
                    self.interface_num_vector[self.interface_types[i]] += [module_type[i+1]]
        
        for interface_type in self.interface_types:
            self.interface_num_vector[interface_type] = np.array(self.interface_num_vector[interface_type]).reshape([len(self.interface_num_vector[interface_type]), 1])

    def cvx_create_obj(self):
        diag_vec = []
        system_diag_vec = []
        selector_dim = 0

        for module_dim in self.unit_dim_vector:
            m_dim = module_dim if module_dim else 1
            selector_vector = np.zeros(self.system_dim)   
            unit_vector = np.zeros(self.system_dim)   

            selector_vector[selector_dim : (selector_dim + m_dim)] = 1 / m_dim
            unit_vector[selector_dim : (selector_dim + m_dim)] = 1
            selector_dim += m_dim
            diag_vec.append(selector_vector)
            system_diag_vec.append(unit_vector)
        
        diag_matrix = block_diag(diag_vec)
        self.system_occupied_coef_matrix = diag_matrix
        self.system_diag_matrix = block_diag(system_diag_vec)
        
        self.cvx_obj = cp.Minimize(cp.sum_squares(
        # self.cvx_obj = cp.Minimize(cp.sum( #* linear sum version
            (diag_matrix @ (self.task_alloc_decision @ np.ones(self.task_num) 
                            + self.broken_vector + self.occupied_vector))))
    
    def cvx_check(self):
        print("---------cvx check point----------")
        print(f"""cvx var: {self.task_alloc_decision}, 
                  var size: {self.task_alloc_decision.shape},
                  obj func: {self.cvx_obj},
                  constraints: {self.cvx_constraints}
               """)
    
    def generate_broken_and_occupied_and_interfaces(self, broken_vector, occupied_vector, occupied_interface_vector):
        self.broken_vector = self.none_or_not(broken_vector)

        #* need to avoid conflict with the broken_vector
        self.occupied_vector = self.none_or_not(occupied_vector)
        self.occupied_vector =  self.occupied_vector ^ self.broken_vector & self.occupied_vector

        self.occupied_interface = self.random_occupied_interfaces(occupied_interface_vector)

    def cvx_create_vars(self):
        # self.task_alloc_decision = cp.Variable((self.system_dim, self.task_num), integer=True)
        self.task_alloc_decision = cp.Variable((self.system_dim, self.task_num), boolean=True)

    def cvx_set_constraints(self):
        self.cvx_constraints = [
            # 0 <= self.task_alloc_decision,
            # self.task_alloc_decision <= 1, #* C1: has created boolean var
            self.task_alloc_decision @ np.ones(self.task_num) + 
                self.broken_vector + self.occupied_vector <= self.modules, #* C3 not alloc on broken/occupied modules
            ]
        
        #* C2 hw type constraints of task
        for module_type in range(len(self.module_types)):
            selector_vector = np.zeros(self.system_dim)
            last_id = 0
            selector_index = 0
            for module_id in range(module_type, len(self.unit_dim_vector), 
                                   len(self.module_types)):

                for delta in range(last_id, module_id):
                    selector_index += self.unit_dim_vector[delta] if self.unit_dim_vector[delta] else 1
                last_id = module_id

                increment = self.unit_dim_vector[module_id] if self.unit_dim_vector[module_id] else 1
                selector_vector[selector_index : selector_index + increment ] = 1
            if module_type:
                selector_matrix = np.vstack([selector_matrix, selector_vector])
            else:
                selector_matrix = selector_vector

        hw_type_check_matrix = np.zeros([len(self.module_types), self.task_num])
        for task_id in range(len(self.task_set)):
            hw_type_check_matrix[self.task_set[task_id][0]][task_id] = 1
        self.cvx_constraints += [selector_matrix @ self.task_alloc_decision == hw_type_check_matrix]

        #* C5: interface constraints
        self.task_interface_request_matrix = {}
        for interface_type_id in range(len(self.interface_types)):
            task_interface_request_matrix = np.diag([comp_task[interface_type_id + 1] 
                                                     for comp_task in self.task_set])
            self.task_interface_request_matrix[self.interface_types[interface_type_id]] = \
                task_interface_request_matrix
            
            #! the DIMENSION matters! If the dimension does not match, the constraint will go infeasible
            #! at once. For the below, np.ones([x, 1]) is of size (x, 1),
            #! not equal to np.ones(x) with size (x, )
            self.cvx_constraints += [self.system_diag_matrix @ self.task_alloc_decision 
                                     @ task_interface_request_matrix @ np.ones([len(self.task_set), 1])
                                     + self.occupied_interface[self.interface_types[interface_type_id]]
                                     <= self.interface_num_vector[self.interface_types[interface_type_id]]]

    def random_occupied_interfaces(self, occupied_interface):
        if occupied_interface:
            return occupied_interface
        else:
            interface_vector = {}            
            for interface_type in self.interface_types:
                dim = self.interface_num_vector[interface_type].shape
                rand_interface_rate = np.random.rand(*dim)
                interface_vector[interface_type] = np.zeros(dim)
                for i in range(len(interface_vector[interface_type])):
                    interface_number = self.interface_num_vector[interface_type][i]
                    if (rand_interface_rate[i] < self.p) and (interface_number > 1):
                        interface_vector[interface_type][i] = np.random.randint(1, interface_number)
            return interface_vector

    def none_or_not(self, target_vec):
        """used for probabilistic generation of broken/occupied modules"""
        if target_vec:
            return np.array(target_vec).flatten()
        else:
            return np.where(np.random.rand(len(self.modules)) < self.p, 1, 0) * np.array(self.modules)

    def check_point(self):
        print("---------------original check point-----------")
        print("system dim: ", self.system_dim, 
              "\nunit dim: ", self.unit_dim_vector,
              "\nbroken_vector: ", self.broken_vector,
              "\noccupied vector: ", self.occupied_vector,
              f"\noccupied interfaces:\n{self.occupied_interface}",
              f"\ninterface number vector:\n{self.interface_num_vector}")
