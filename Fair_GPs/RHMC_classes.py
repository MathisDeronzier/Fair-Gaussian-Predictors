import torch                                       # main tensor library
import gpytorch
import numpy as np                                 # numeric utilities
from time import time                              # to measure training time


torch.set_default_dtype(torch.float64)

from Kernel_classe import GaussianKernel, MaternKernel, median_heuristic
from Optim_Method import mmd_loss, mmd_grad


class CustomException(Exception):
    pass

class OutDomainError(CustomException):
    pass

class ConstraintError(CustomException):
    pass


class Reflex_HMC:

    """
    Parameters
    ----------
    dim : int
        Dimension of the model. 
    
    target_logpdf : callable[torch.Tensor] -> torch.Tensor
        Unnormalized pdf of the target position distribution.

    grad_logpdf : callable[torch.Tensor] -> torch.Tensor
        Gradient of the logpdf.

    mass_matrix : Tensor (dim, dim)
        Positive-definite mass matrix defining the kinetic energy of the Hamiltonian dynamics.

    inv_mass_matrix : Tensor (dim, dim)
        Inverse of the mass matrix.

    
    Attributes
    ----------
    history : list[dict]
        List of state logs for each iteration

        Keys
        ----
        accr : float        Acceptance rate
        num_step : int       Number of Leapfrog steps
        traj_x : list[Tensor] | None       Position trajectory of the Hamiltonian dynamic, None if the store_traj flag is set to False
        reflex_logs : dict      Logs of the reflected Hamiltonian dynamic
    
    events : list[tuple[int, str]]
        List of events as (iteration number, event)
    """


    def __init__(self, dim: int, target_logpdf: callable, grad_logpdf: callable, mass_matrix: Tensor, inv_mass_matrix: Tensor):
        

        self.dim = dim  # int: dimension of the model
        self.target_logpdf = target_logpdf   # target_logpdf(X: torch.Tensor) -> torch.Tensor:  Unnormalized pdf of the target position distribution at X
        self.grad_logpdf = grad_logpdf    # grad_logpdf(X: torch.Tensor) -> torch.Tensor:    Gradient of the potential at X

        self.mass_matrix = mass_matrix      # Tensor: (dim, dim)
        self.inv_mass_matrix = inv_mass_matrix      # Tensor: (dim, dim)
        self.momentum_dist = gpytorch.distributions.MultivariateNormal(torch.zeros(dim), self.mass_matrix)   # Distribution:     Target distribution for the momentum
        #self.momentum_dist = torch.distributions.MultivariateNormal(torch.zeros(dim), covariance_matrix=self.mass_matrix)


        self.dichotomy_depth = 9

        # logs
        self.history = list()       # list of state dictionnaries for each iteration of the algorithm
        self.events = list()     # list of tuples (iteration number: int, event: str)
        self.store_intersection = False   # Storage of the intersection points active or not
        self.store_traj = False     # Storage of the trajectories for each iteration active or not
        self.print_events = True    # Print the message of an event when it happens
    

    def clear_logs(self):
        self.history.clear()
        self.events.clear()
    

    def add_event(self, iteration, message):
        self.events.append((iteration, message))
        if self.print_events:
            print("It ", iteration, ": ", message)

    
    def make_step_count_sampler(self, length_range, step_size):
        return lambda:torch.randint(int(np.floor(length_range[0]/step_size)), int(np.ceil(length_range[1]/step_size)), ()).item()



    def pretuning(self, x0: torch.Tensor, step_size: float, length_range: list, reflex_potential: callable, reflex_grad: callable, reflex_level: float):

        """
        Procedure to quickly tune the step size before the burn-in phase.

        Parameters
        ----------
        x0 : torch.Tensor (dim,)
            Initial position
        step_size : float
            Initial step size
        length_range : list [min, max]
            Minimum and maximum of the trajectory length
        reflex_potential(X: torch.Tensor (dim,)): -> float
            Potential defining the level set where the reflection occurs
        reflex_grad(X: torch.Tensor (dim,)): -> torch.Tensor (dim,)
            Gradient of reflex_potential
        reflex_level : float
            Value of the level-set
        
        
        Returns
        -------
        step_size : float
        """

        # Leapfrog steps larger than the thickness of the support
        with torch.inference_mode():
            nb_error = 4
            while nb_error > 3: 
                
                nb_error = 0
                for i in range(10):
                    proposed_start_P = self.momentum_dist.sample()

                    nb_step = int(np.ceil(length_range[1]/step_size))

                    # Leapfrog steps
                    try:
                        proposed_X, proposed_P, traj_x, reflex_logs = self.RLeapfrog(x0, proposed_start_P, step_size, nb_step, reflex_potential, reflex_grad, reflex_level)
                    except OutDomainError:
                        nb_error += 1
                    
                if nb_error > 3:
                    step_size /= 10
                    print("Try with step size = ", step_size)

        print("Base step size : ", step_size)

        return step_size



    def run(self, X_init, sample_size: int, reflex_potential: callable, reflex_grad: callable, reflex_level: float, length_range: list, list_step_size: list[float], tuning=False, tuning_q1=0.0, tuning_q2=0.5, step_tuning_damping=1):

        """
        Parameters
        ----------
        X_init : torch.Tensor (dim,)
            Initial position
        reflex_potential(X: torch.Tensor (dim,)): -> float
            Potential defining the level set where the reflection occurs
        reflex_grad(X: torch.Tensor (dim,)): -> torch.Tensor (dim,)
            Gradient of reflex_potential
        reflex_level : float
            Value of the level-set
        length_range : list [min, max]
            Minimum and maximum of the trajectory length
        list_step_size : list[float]
            List step sizes for Leapfrog chosen uniformly at random
        tuning : bool
            If True, start a tuning run
        
        Returns
        -------
        sample : list[torch.Tensor (dim,)]
        """


        self.clear_logs()

        
        with torch.inference_mode():
            

            current_X = X_init

            sample = [current_X.detach().clone()]

            if tuning:
                step_size = list_step_size[torch.randint(len(list_step_size), ()).item()]


            i = 0
            while i < sample_size:
                state = dict()

                proposed_start_P = self.momentum_dist.sample()

                # random number of steps
                if not tuning:
                    step_size = list_step_size[torch.randint(len(list_step_size), ()).item()]
                step_count_sampler = self.make_step_count_sampler(length_range, step_size)
                num_step = step_count_sampler()


                # Leapfrog steps
                try:
                    proposed_X, proposed_P, traj_x, reflex_logs = self.RLeapfrog(current_X, proposed_start_P, step_size, num_step, reflex_potential, reflex_grad, reflex_level)
                except CustomException as error:
                    self.add_event(i, error)
                    continue


                if tuning:
                    self.reflex_inspection(reflex_logs)
                    list_gap = reflex_logs["list_gap"]

                    target_nb_step = 3    # target minimum number of steps between two consecutives reflexions
                    if list_gap:
                        # Compute the mean gap for values between the quantiles tuning_q1 and tuning_q2
                        k1 = int(np.ceil(tuning_q1 * len(list_gap)))
                        k2 = int(np.ceil(tuning_q2 * len(list_gap)))

                        x_part = np.partition(list_gap, k2 - 1)
                        mean = np.mean(np.partition(x_part[:k2], k1 - 1)[k1:k2])
                        step_size = step_size * ((mean/target_nb_step) ** step_tuning_damping)

                        message = (f"Average number of steps within quantiles {tuning_q1} and {tuning_q2} : {mean:.5f}\n"
                        f"Set the step size to {step_size:.5f}")
                        self.add_event(i, message)


                logaccr = self.target_logpdf(proposed_X) + self.momentum_dist.log_prob(proposed_P) - self.target_logpdf(current_X) - self.momentum_dist.log_prob(proposed_start_P)

                # Acceptance rate
                accr = min(torch.tensor(1), torch.exp(logaccr))
                self.reflex_inspection(reflex_logs)
                print("Iteration", i)
                print("Total number of reflexions : ", reflex_logs["num_reflex"])
                print("Acceptance rate : ", accr)
                if torch.rand(1) < accr:
                    current_X = proposed_X
                    # current_P = proposed_P

                # Store results
                sample.append(current_X.detach().clone())

                state["accr"] = accr
                state["num_step"] = num_step
                if self.store_traj:
                    state["traj_x"] = traj_x
                else:
                    state["traj_x"] = None
                state["reflex_logs"] = reflex_logs
                state["step_size"] = step_size
                self.history.append(state)

                if i%10 == 0:
                    print("Iter ", i, "/", sample_size)

                i += 1
        
        return sample
    


    def reflex_inspection(self, reflex_logs):

        """ 
        reflex_logs : dict

            Keys
            ----
            reflex_indices : list        List of all steps indices at which a reflection occurs, 
            intersections : list        List of all intersections locations
            num_reflex : int        Total number of reflections
            list_gap : list         List of step counts between consecutive reflections
        """

        list_gap = list()
        indices = reflex_logs["reflex_indices"]
        num_reflex = len(indices)
        reflex_logs["num_reflex"] = num_reflex

        i = 0
        while i < num_reflex - 1:
            # Count repetitions
            j = i + 1
            while j < num_reflex and indices[j] == indices[i]:
                j += 1

            k = j - i

            if k == 1:
                list_gap.append(indices[i + 1] - indices[i])
            else:
                list_gap.extend([1 / k] * (k - 1))
                if j < num_reflex:
                    list_gap.append(indices[j] - indices[i])

            i = j

        reflex_logs["list_gap"] = list_gap

    


    

    def RLeapfrog(self, x0: torch.Tensor, p0: torch.Tensor, step: float, num_step: int, reflex_potential: callable, reflex_grad: callable, reflex_level: float):

        def logs(i):
            traj_x.append(x1)
            if list_intersections:
                reflex_logs["reflex_indices"].extend([i]*len(list_intersections))
                if self.store_intersection:
                    reflex_logs["intersections"].extend(list_intersections)
        

        reflex_logs = {"reflex_indices": list(), 
                       "intersections": list()}
        traj_x = list()
        list_intersections = list()

        # First half step for momentum
        x1 = x0
        p1 = p0 - step*0.5 * self.grad_logpdf(x0)

        traj_x.append(x1)

        # Full steps
        for i in range(num_step-1):
            x1, p1, list_intersections = self.RLeapfrog_pos_step(x1, p1, step, reflex_potential, reflex_grad, reflex_level)
            p1 = p1 - step * self.grad_logpdf(x1)

            logs(i)
            

        # Last half step
        i = num_step - 1
        x1, p1, list_intersections = self.RLeapfrog_pos_step(x1, p1, step, reflex_potential, reflex_grad, reflex_level)
        p1 = p1 - step*0.5 * self.grad_logpdf(x1)

        logs(i)

        return x1, p1, traj_x, reflex_logs
    
    
    def RLeapfrog_pos_step(self, x1: torch.Tensor, p1: torch.Tensor, step: float, reflex_potential: callable, reflex_grad: callable, reflex_level: float):
        
        """
        Perform a single Leapfrog position step with reflection.

        Returns
        -------
        x : torch.Tensor
            Updated position
        p : torch.Tensor
            Updated momentum (reflection only)
        list_intersections : list[torch.Tensor]
            List of successive positions of reflections.
        """

        list_intersections = list()

        direction = step * (self.inv_mass_matrix @ p1)
        x2 = x1 + direction

        remaining_step = step
        
        while reflex_potential(x2) > reflex_level:

            if len(list_intersections) > 3:
                raise OutDomainError("More than 3 reflections in a row.")

            # Search the intersection by dichotomy
            intersection, proportion = self.intersection_search(x1, direction, reflex_potential, reflex_level)

            list_intersections.append(intersection)


            # Update the position and the momentum
            grad = reflex_grad(intersection)
            gradw = self.inv_mass_matrix @ grad
            dot = torch.dot(p1, gradw)
            p1 = p1 - 2*dot/torch.dot(grad, gradw) * grad
            remaining_step = (1-proportion) * remaining_step
            direction = remaining_step * (self.inv_mass_matrix @ p1)
            x2 = intersection + direction
            x1 = intersection

        
        return x2, p1, list_intersections
    

    def intersection_search(self, x_start, direction, reflex_potential, reflex_level):

        """
        Search the intersection between the segment [x_start, x_start + direction] and the potential level by dichotomy when :
            reflex_potential(x_start) < reflex_level    and
            reflex_potential(x_start + direction) > reflex_level.
        Return the intersection and the proportion of the segment needed to attain the intersection.
        If, reflex_potential(x_start) > reflex_level,
        and if the potential remains superior to reflex_level along all steps of the dichotomy, raises an OutDomainError.
        """

        proportion = 0.5
        for i in range(self.dichotomy_depth):
            x_prop = x_start + proportion * direction
            if reflex_potential(x_prop) > reflex_level:
                proportion -= 2**(-(i+2))
            else:
                proportion += 2**(-(i+2))
        
        intersection = x_start + proportion * direction

        # The potential remains superior to reflex_level along all steps of the dichotomy
        eps = 2**(-self.dichotomy_depth+2)
        if proportion < 2**(-self.dichotomy_depth+1) + eps:
            if reflex_potential(intersection) > reflex_level and reflex_potential(x_start) > reflex_level:
                raise OutDomainError("Unable to find the intersection.")
        
        return intersection, proportion
