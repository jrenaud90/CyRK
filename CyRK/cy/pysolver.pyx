# distutils: language = c++
# cython: boundscheck=False, wraparound=False, nonecheck=False, cdivision=True, initializedcheck=False
include "CyRK/cy/lu_initialize.pxi"

from libc.string cimport memcpy
from libcpp.cmath cimport fmin, fabs
from libcpp.vector cimport vector

from CyRK.cy.common cimport (
    INF, EPS_100, CyrkErrorCodes, c_get_error_message, find_expected_size, dbl_NAN, MAX_SIZET_SIZE)
from CyRK.cy.cysolver_api cimport ProblemConfig, LSODAConfig
from CyRK.cy.events cimport Event, EventFunc

import numpy as np
cimport numpy as cnp
cnp.import_array()

# =====================================================================================================================
# PySolver Class (holds the intergrator class and reference to the python diffeq function)
# =====================================================================================================================
cdef class PySolver(WrapCySolverResult):

    cpdef set_pydiffeq(
            self,
            object diffeq_func,
            tuple args,
            size_t num_y,
            size_t num_dy,
            bint pass_dy_as_arg = False
            ):
        
        # Install differential equation function and any additional args
        self.diffeq_func = diffeq_func
        if args is None:
            self.args     = None
            self.use_args = False
        else:
            if len(args) == 0:
                # Empty tuple provided. Don't use args.
                self.args     = None
                self.use_args = False
            else:
                self.args     = args
                self.use_args = True
        
        # Build python-safe arrays
        self.num_y  = num_y
        self.num_dy = num_dy

        if pass_dy_as_arg:
            self.pass_dy_as_arg = True
        else:
            self.pass_dy_as_arg = False

    cpdef set_problem_parameters(
            self,
            object py_diffeq,
            tuple time_span,
            const double[::1] y0,
            str method = 'RK45',
            const double[::1] t_eval = None,
            bint dense_output = False,
            object events = None,
            tuple args = None,
            size_t expected_size = 0,
            size_t num_extra = 0,
            double first_step = 0.0,
            double max_step = INF,
            rtol = 1.0e-3,
            atol = 1.0e-6,
            size_t max_num_steps = 0,
            size_t max_ram_MB = 2000,
            bint pass_dy_as_arg = False,
            bint force_retain_solver = True,  # This is defaulted to False in cysolver, but true for pysolver just to help avoid making Python mad by deallocating memory it might be using.
            double min_step = 0.0,
            object lband = None,
            object uband = None
            ):
        # An exception held from an earlier problem must not be raised for this one.
        self.p_stored_exception = None

        # Parse method
        method = method.lower()
        cdef ODEMethod integration_method = ODEMethod.RK45
        if method == "rk23":
            integration_method = ODEMethod.RK23
        elif method == "rk45":
            integration_method = ODEMethod.RK45
        elif method == 'dop853':
            integration_method = ODEMethod.DOP853
        elif method == 'bdf':
            integration_method = ODEMethod.BDF
        elif method == 'lsoda':
            integration_method = ODEMethod.LSODA
        elif method == 'radau':
            integration_method = ODEMethod.RADAU
        elif method == 'tsit5':
            integration_method = ODEMethod.TSIT5
        elif method == 'vern7':
            integration_method = ODEMethod.VERN7
        elif method == 'vern8':
            integration_method = ODEMethod.VERN8
        else:
            raise NotImplementedError(
                "ERROR: `PySolver::set_problem_parameters` - "
                f"Unknown or unsupported integration method provided: {method}.\n"
                f"Supported methods are: RK23, RK45, DOP853, Tsit5, Vern7, Vern8, BDF, LSODA, RADAU."
                )

        cdef CySolverResult* cyresult_ptr = self.cyresult_uptr.get()
        if self.cyresult_uptr:
            # Already have a solution class created.
            # Is this the same integration method? If it is then we can reuse the solution class.
            if integration_method != cyresult_ptr.integrator_method:
                # Need to make a new cysolver object
                self.build_cyresult(integration_method)
        else:
            self.build_cyresult(integration_method)
        cyresult_ptr = self.cyresult_uptr.get()
        if not cyresult_ptr:
            raise RuntimeError("ERROR: `PySolver::set_problem_parameters` - CySolverResult was not constructed.")

        cdef ProblemConfig* base_config_ptr = cyresult_ptr.config_uptr.get()
        cdef CySolverBase* cysolver_ptr = cyresult_ptr.solver_uptr.get()
        if not cysolver_ptr:
            raise AttributeError("ERROR: `PySolver::set_problem_parameters` - CySolver not set within CySolverResult object.")

        # Parse y0
        cdef size_t i, y_i
        cdef size_t num_y  = y0.size
        cdef size_t num_dy = num_y + num_extra

        # A reused solution keeps the solver, and the solver's dependent variable storage is shared
        # with numpy arrays that were built for the previous problem's size. Changing the number of
        # dependent variables is therefore not supported; the user must build a new solver instead.
        # This is checked before anything is resized so that a rejected call leaves the solution as
        # it was.
        if base_config_ptr.initialized and (num_y != base_config_ptr.num_y):
            raise AttributeError(
                "ERROR: `PySolver::set_problem_parameters` - "
                f"Can not reuse a solution with a different number of dependent variables "
                f"(this problem has {num_y}; the reused solution has {base_config_ptr.num_y}).\n"
                "Build a new solver by not providing `solution_reuse` (or by providing a new "
                "`PySolver` instance) when the number of dependent variables changes."
                )

        cdef vector[double] y0_vec = vector[double](num_y)
        for i in range(num_y):
            y0_vec[i] = y0[i]

        # We need to set the number of ys now because we need the now state pointers. 
        # These pointers could change which memory they are pointing to if by setting the num_y later 
        # causes a realloc of the underlying vectors.
        cdef CyrkErrorCodes setup_status = cysolver_ptr.resize_num_y(num_y, num_dy)
        if setup_status != CyrkErrorCodes.NO_ERROR:
            raise Exception("ERROR: `PySolver::set_problem_parameters` - Error raised while setting number of ys: {setup_status}.")

        # Setup python diffeq
        self.set_pydiffeq(py_diffeq, args, num_y, num_dy, pass_dy_as_arg)

        # Pass python pointers to C++ classes.
        cdef DiffeqMethod diffeq_func = <DiffeqMethod>self.diffeq
        cysolver_ptr.set_cython_extension_instance(<cpy_ref.PyObject*>self, diffeq_func)

        # Pull in current state pointers from CySolver C++ object to this object so that `self.diffeq` can update the "now" attributes.
        cdef NowStatePointers solver_state = cysolver_ptr.get_now_state()
        self.set_state(cysolver_ptr, &solver_state)

        # Update other configurations now
        if len(time_span) != 2:
            raise AttributeError("ERROR: `PySolver::set_problem_parameters` - Unexpected size found for the provided `time_span`.")
        cdef double t_start = time_span[0]
        cdef double t_end   = time_span[1]

        # Update configurations. Every method now shares the base configuration class.
        cdef ProblemConfig* problem_config_ptr = base_config_ptr

        # Pass python pointers to C++ classes.
        problem_config_ptr.cython_extension_class_instance = <cpy_ref.PyObject*>self
        problem_config_ptr.py_diffeq_method                = <DiffeqMethod>self.diffeq
        
        # Set required arguments.
        # diffeq_ptr - unused for PySolver.
        problem_config_ptr.t_start = t_start
        problem_config_ptr.t_end = t_end
        problem_config_ptr.y0_vec = y0_vec

        # Parse Events
        problem_config_ptr.check_events = False
        problem_config_ptr.events_vec.resize(0)
        cdef size_t num_events = 0
        cdef int event_direction 
        cdef size_t event_max_allowed
        cdef object terminal
        cdef EventFunc cyevent_func = NULL
        cdef CyrkErrorCodes event_setup_status = CyrkErrorCodes.NO_ERROR
        cdef PyEventMethod pyevent_check_func = <PyEventMethod>self.check_pyevent
        cdef object py_event
        if events is not None:
            self.events_list = list()
            if type(events) in (tuple, list):
                for py_event in events:
                    self.events_list.append(py_event)
                    num_events += 1
            else:
                self.events_list.append(events)
                num_events = 1

            problem_config_ptr.check_events = True
            problem_config_ptr.events_vec.reserve(num_events)

            # Build events vector
            for i in range(num_events):
                # Pull out properties the user may have set.
                event_direction = getattr(self.events_list[i], 'direction', 0)
                terminal        = getattr(self.events_list[i], 'terminal', None)
                if not terminal:
                    # As in SciPy, an unset, False, or zero `terminal` marks an event that never ends the integration.
                    event_max_allowed = getattr(self.events_list[i], 'max_allowed', MAX_SIZET_SIZE)
                elif terminal < 0:
                    raise ValueError(
                        f"Event {i}: `terminal` must be a bool or a non-negative int (got {terminal}).")
                else:
                    # True ends the integration at the first occurrence; an int n ends it at the n-th.
                    event_max_allowed = <size_t>terminal
            
                # Build events with null pointers - we won't use the cython version of the event checker function
                problem_config_ptr.events_vec.emplace_back(cyevent_func, event_max_allowed, event_direction)
                
                # Set up other properties so it can work with PySolver
                problem_config_ptr.events_vec[i].pyevent_index = i
                event_setup_status = problem_config_ptr.events_vec[i].set_cython_extension_instance(
                    <cpy_ref.PyObject*>self,
                    pyevent_check_func
                    )
                if event_setup_status != CyrkErrorCodes.NO_ERROR:
                    raise Exception(f"ERROR: `PySolver.set_problem_parameters` - Failed to setup pyhooks in Event class (event index {i}).")
            
            # Setup a python-safe array used in pyevent solver.
            self.y_tmp_arr  = np.empty(self.num_dy, dtype=np.float64, order='C')
            self.y_tmp_view = self.y_tmp_arr

        # Parse t_eval
        cdef size_t t_eval_size = 0
        if t_eval is None:
            problem_config_ptr.t_eval_provided = False
            problem_config_ptr.t_eval_vec.resize(0)
        else:
            t_eval_size = t_eval.size
            problem_config_ptr.t_eval_provided = True
            problem_config_ptr.t_eval_vec.resize(t_eval_size)
            for i in range(t_eval_size):
                problem_config_ptr.t_eval_vec[i] = t_eval[i]
        
        # Parse rtol and atol. Each may be any real scalar (Python or numpy, float or int) or an array.
        cdef const double[::1] rtol_view = np.ascontiguousarray(rtol, dtype=np.float64).reshape(-1)
        cdef size_t rtol_size = rtol_view.size
        if rtol_size > 1 and rtol_size != num_y:
            raise AttributeError("ERROR: `PySolver.set_problem_parameters` - Provided rtol array size must be 1 or the number of dependent variables.")
        problem_config_ptr.rtols.resize(rtol_size)
        for y_i in range(rtol_size):
            problem_config_ptr.rtols[y_i] = rtol_view[y_i]

        cdef const double[::1] atol_view = np.ascontiguousarray(atol, dtype=np.float64).reshape(-1)
        cdef size_t atol_size = atol_view.size
        if atol_size > 1 and atol_size != num_y:
            raise AttributeError("ERROR: `PySolver.set_problem_parameters` - Provided atol array size must be 1 or the number of dependent variables.")
        problem_config_ptr.atols.resize(atol_size)
        for y_i in range(atol_size):
            problem_config_ptr.atols[y_i] = atol_view[y_i]
        
        # Parse expected size
        cdef size_t expected_size_touse = expected_size
        cdef double rtol_tmp
        cdef double min_rtol = INF
        if expected_size_touse == 0:
            for i in range(problem_config_ptr.rtols.size()):
                rtol_tmp = problem_config_ptr.rtols[i]
                if rtol_tmp < EPS_100:
                    rtol_tmp = EPS_100
                min_rtol = fmin(min_rtol, rtol_tmp)
            expected_size_touse = find_expected_size(num_y, num_extra, fabs(t_end - t_start), min_rtol)
        problem_config_ptr.expected_size = expected_size_touse

        # Parse first step size
        if first_step < 0.0:
            raise AttributeError("ERROR: `PySolver::set_problem_parameters` - First step size must be a postive float (or 0.0 to use automatic finder).")
        problem_config_ptr.first_step_size = first_step
    
        # Parse maximum step size
        if max_step <= 0.0:
            raise AttributeError("ERROR: `PySolver::set_problem_parameters` - Maximum step size must be a postive float.")
        problem_config_ptr.max_step_size = max_step

        # Parse the options that only apply to LSODA.
        cdef LSODAConfig* lsoda_config_ptr = NULL
        if integration_method == ODEMethod.LSODA:
            lsoda_config_ptr = <LSODAConfig*>problem_config_ptr
            if min_step < 0.0:
                raise AttributeError("ERROR: `PySolver::set_problem_parameters` - Minimum step size must not be negative.")
            lsoda_config_ptr.min_step_size = min_step
            # A Jacobian bandwidth of `None` leaves the Jacobian dense.
            lsoda_config_ptr.num_lower = MAX_SIZET_SIZE if lband is None else <size_t>lband
            lsoda_config_ptr.num_upper = MAX_SIZET_SIZE if uband is None else <size_t>uband
        elif (min_step != 0.0) or (lband is not None) or (uband is not None):
            raise AttributeError(
                "ERROR: `PySolver::set_problem_parameters` - "
                f"`min_step`, `lband`, and `uband` are only supported by the LSODA method (got {method})."
                )

        # Parse other flags
        problem_config_ptr.capture_dense_output = dense_output
        problem_config_ptr.force_retain_solver  = force_retain_solver
        problem_config_ptr.num_extra            = num_extra
        problem_config_ptr.capture_extra        = num_extra > 0
        problem_config_ptr.max_num_steps        = max_num_steps
        problem_config_ptr.max_ram_MB           = max_ram_MB

        # Load config into cysolution
        cdef CyrkErrorCodes status_code = cyresult_ptr.setup()

        # The setup evaluates the diffeq at the initial state; an exception there is the user's to see first.
        self.p_raise_stored_exception()

        if status_code != CyrkErrorCodes.NO_ERROR:
            raise Exception(
                f"ERROR: `PySolver::set_problem_parameters` - Error during config setup. Error Code: {status_code}. "
                f"Message: {c_get_error_message(status_code).decode('utf-8')}")

    cpdef solve(self):
        WrapCySolverResult.solve(self)
        self.p_raise_stored_exception()

    def call(self, double t):
        """ Call the dense output interpolater and return y """
        # With extra outputs, each call evaluates the Python diffeq once more.
        result = WrapCySolverResult.call(self, t)
        self.p_raise_stored_exception()
        return result

    def call_vectorize(self, double[::1] t_view):
        """ Call the dense output interpolater and return y """
        result = WrapCySolverResult.call_vectorize(self, t_view)
        self.p_raise_stored_exception()
        return result

    cdef void p_store_exception(self, object error) noexcept:
        # Keep the first exception and stop the solver; the step in progress finishes on NaN rates without saving data.
        if self.p_stored_exception is None:
            self.p_stored_exception = error
        if self.cysolver_ptr:
            self.cysolver_ptr.set_external_error(CyrkErrorCodes.PYTHON_FUNCTION_ERROR)

    cdef void p_fill_dy_nan(self) noexcept:
        cdef size_t dy_i
        for dy_i in range(self.num_dy):
            self.dy_now_ptr[dy_i] = dbl_NAN

    cdef p_raise_stored_exception(self):
        # Raise (once) the exception a Python diffeq or event raised while the C++ solver was running.
        cdef object error = self.p_stored_exception
        if error is not None:
            self.p_stored_exception = None
            raise error

    cdef void set_state(self, CySolverBase* solver_ptr, NowStatePointers* solver_state_ptr) noexcept:

        self.cysolver_ptr = solver_ptr
    
        self.t_now_ptr  = solver_state_ptr.t_now_ptr
        self.y_now_ptr  = solver_state_ptr.y_now_ptr
        self.dy_now_ptr = solver_state_ptr.dy_now_ptr

        # Create memoryviews of the pointers
        self.y_now_view  = <double[:self.num_y]>self.y_now_ptr

        # Create numpy arrays which will be passed to the python diffeq.
        # We need to make sure that this is a not a new ndarray, but one that points to the same data. 
        # That is why we use `PyArray_SimpleNewFromData` instead of a more simple `asarray`.
        # Note that it is not safe to return these arrays outside of this class because they may get deallocated while
        # the numpy array still points to the underlying memory.
        cdef cnp.npy_intp[1] shape
        cdef cnp.npy_intp* shape_ptr = &shape[0]
        shape_ptr[0] = <cnp.npy_intp>self.num_y
        
        self.y_now_arr = cnp.PyArray_SimpleNewFromData(1, shape_ptr, cnp.NPY_DOUBLE, self.y_now_ptr)
        
        # Do the same for dy if the user provided the appropriate kind of differential equation.
        if self.pass_dy_as_arg:
            self.dy_now_view = <double[:self.num_dy]>self.dy_now_ptr
            shape[0]         = <cnp.npy_intp>self.num_dy  # dy may have a larger shape than y
            self.dy_now_arr  = cnp.PyArray_SimpleNewFromData(1, shape_ptr, cnp.NPY_DOUBLE, self.dy_now_ptr)

    cdef void diffeq(self) noexcept:
        # The C++ solver calls this through a noexcept hook, so a Python exception can not travel through it. One raised
        # by the diffeq (or a KeyboardInterrupt) is stored, the solver is told to stop, and `solve` raises it once the
        # solver returns. NaN rates stand in for dy until then, without calling the diffeq again.
        if self.p_stored_exception is not None:
            self.p_fill_dy_nan()
            return
        try:
            if self.pass_dy_as_arg:
                if self.use_args:
                    self.diffeq_func(self.dy_now_arr, self.t_now_ptr[0], self.y_now_arr, *self.args)
                else:
                    self.diffeq_func(self.dy_now_arr, self.t_now_ptr[0], self.y_now_arr)
            else:
                if self.use_args:
                    self.dy_now_view = self.diffeq_func(self.t_now_ptr[0], self.y_now_arr, *self.args)
                else:
                    self.dy_now_view = self.diffeq_func(self.t_now_ptr[0], self.y_now_arr)
                # num_dy is larger than num_y when extra outputs are captured; a shorter array would be read past its
                # end below.
                if <size_t>self.dy_now_view.shape[0] < self.num_dy:
                    raise ValueError(
                        f"The diffeq returned {self.dy_now_view.shape[0]} values; {self.num_dy} are expected "
                        f"({self.num_y} dependent variables and {self.num_dy - self.num_y} extra outputs).")
                # Since we do not have a static dy that we can pass to the function and use in the solver we must copy
                # over the values from the newly created dy memory view.
                memcpy(self.dy_now_ptr, &self.dy_now_view[0], sizeof(double) * self.num_dy)
        except BaseException as error:
            self.p_store_exception(error)
            self.p_fill_dy_nan()

    cdef double check_pyevent(
            self,
            size_t event_index,
            double t,
            double* y_ptr) noexcept:

        # An exception raised by an event is handled as one raised by the diffeq (see `diffeq`).
        if self.p_stored_exception is not None:
            return dbl_NAN

        # Convert pointer to python object so it can be passed to the python event function
        # TODO: Explore ways to improve performance of this function.
        cdef size_t y_i
        for y_i in range(self.num_dy):
            self.y_tmp_view[y_i] = y_ptr[y_i]

        cdef double result = dbl_NAN
        try:
            if self.use_args:
                result = self.events_list[event_index](t, self.y_tmp_arr, *self.args)
            else:
                result = self.events_list[event_index](t, self.y_tmp_arr)
        except BaseException as error:
            self.p_store_exception(error)
            result = dbl_NAN
        return result

# =====================================================================================================================
# PySolver wrapper function
# =====================================================================================================================
def pysolve_ivp(
        object py_diffeq,
        tuple time_span,
        const double[::1] y0,
        str method = 'RK45',
        const double[::1] t_eval = None,
        bint dense_output = False,
        object events = None,
        tuple args = None,
        size_t expected_size = 0,
        size_t num_extra = 0,
        double first_step = 0.0,
        double max_step = INF,
        rtol = 1.0e-3,
        atol = 1.0e-6,
        size_t max_num_steps = 0,
        size_t max_ram_MB = 2000,
        bint pass_dy_as_arg = False,
        PySolver solution_reuse = None,
        bint force_retain_solver = True,
        double min_step = 0.0,
        object lband = None,
        object uband = None
        ):

    # Build PySolver solution storage.
    # These cython extension classes are created as python objects so they have reference counting
    # so it is safe to return objects created in this function without worry of memory leaks.
    if solution_reuse is None:
        solution_reuse = PySolver()

    # Load in user-provided parameters
    solution_reuse.set_problem_parameters(
            py_diffeq,
            time_span,
            y0,
            method,
            t_eval,
            dense_output,
            events,
            args,
            expected_size,
            num_extra,
            first_step,
            max_step,
            rtol,
            atol,
            max_num_steps,
            max_ram_MB,
            pass_dy_as_arg,
            force_retain_solver,
            min_step,
            lband,
            uband)
    
    ##
    # Run the integrator!
    ##
    solution_reuse.solve()
    
    # Return the results.
    return solution_reuse
