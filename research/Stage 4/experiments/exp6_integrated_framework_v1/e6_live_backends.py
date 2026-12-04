"""Actual optimizer and historical routers, entered only through accounting.
Imports and construction do not execute optimization or inference.
"""
from dataclasses import asdict, replace
from e6_contracts import ARMS, digest
from e6_execution_bindings import callable_identity, MODEL_REVISION, GENERATION

class LiveBackends:
    def __init__(self, executor, config):
        self.executor,self.config=executor,config

    def solve(self, operation, stage2, catalog, restrictions, previous, allergies):
        import numpy as np
        import scipy
        from scipy.optimize import milp
        from e6_revision_adapter import build_revision_matrix
        limit=operation.solver_budget_seconds
        if limit is None or not 0 < limit <= 5: raise ValueError("invalid reserved solver budget")
        optimizer=ARMS[operation.arm][0]
        fingerprint=digest({"stage2":stage2,"foods":[f.food_id for f in catalog],
            "nutrients":[f.nutrients_per_serving for f in catalog],"previous":previous,
            "restrictions":repr(restrictions),"allergies":sorted(allergies)})
        options={"time_limit":limit,"mip_rel_gap":.01,"presolve":True,"disp":False}
        def dispatch(**identities):
            matrix=build_revision_matrix(stage2,catalog,restrictions,previous,allergies,optimizer)
            result=milp(c=matrix.c,integrality=matrix.integrality,bounds=matrix.bounds,
                        constraints=matrix.constraints,options=options)
            vector=None if result.x is None else result.x.tolist()
            if vector is not None:
                import numpy as np
                x=np.asarray(vector)
                if (not np.isfinite(x).all() or np.any(x < matrix.bounds.lb-1e-6) or
                    np.any(x > matrix.bounds.ub+1e-6) or
                    np.any(matrix.constraints.A @ x < matrix.constraints.lb-1e-6) or
                    np.any(matrix.constraints.A @ x > matrix.constraints.ub+1e-6) or
                    np.any(abs(x[matrix.integrality != 0]-np.rint(x[matrix.integrality != 0]))>1e-6)):
                    raise ValueError("invalid actual solver incumbent")
            q={} if vector is None else {fid:int(round(v)) for fid,v in zip(matrix.food_ids,vector) if round(v)>0}
            return {**identities,"backend":callable_identity(milp),"scipy":scipy.__version__,
                "matrix_builder":callable_identity(build_revision_matrix),"input_digest":fingerprint,
                "matrix_digest":digest({"c":matrix.c.tolist(),"indices":matrix.constraints.A.indices.tolist(),
                    "indptr":matrix.constraints.A.indptr.tolist(),"data":matrix.constraints.A.data.tolist()}),
                "options":options,"previous":previous,"status":int(result.status),"x":vector,"q":q,
                "objective":None if result.fun is None else float(result.fun),
                "food_order":matrix.food_ids,"excluded_change_constant":matrix.excluded_previous_change_constant}
        return self.executor.execute(operation,dispatch,lambda result:None)

    def route(self, operation, message, dossier, *, session_id, store_dir):
        """Caller must install NestedCallGuard for the entire historical service call."""
        import conversation_service
        def dispatch(**identities):
            value=conversation_service.answer(message,dossier,session_id=session_id,
                store_dir=store_dir,use_llm_explanation=False,
                use_llm_interpretation=ARMS[operation.arm][1]=="guarded_qwen")
            return {**identities,"backend":callable_identity(conversation_service.answer),
                    "input_digest":digest({"message":message,"dossier":dossier}),"value":value}
        return self.executor.execute(operation,dispatch,lambda result:None)

class NestedCallGuard:
    """Scoped interception in an isolated single-process experiment; restores imports.
    Tool and model entries are charged separately. Unregistered legacy solver calls fail closed.
    """
    def __init__(self, executor, operation, solve_revision, config):
        self.executor,self.operation,self.solve_revision,self.config=executor,operation,solve_revision,config
        self.original=[]
        self.sequence=0
        self.calls=[]

    def patch(self,obj,name,value):
        self.original.append((obj,name,getattr(obj,name)))
        setattr(obj,name,value)

    def __enter__(self):
        import chat_service as core
        import infer_bionutrigpt_pipeline_Stage_1_to_4 as pipeline
        import scipy.optimize
        self.patch(core.ps.s3,"solve_meal_plan",self.solve_revision)
        def denied(*args,**kwargs): raise PermissionError("unregistered nested solver call")
        self.patch(core,"milp",denied)
        self.patch(core.ps.s3,"milp",denied)
        # Diagnostic probes are not part of the authorized experiment.
        self.patch(core,"tool_explain_constraint_conflict",lambda *a,**k:{"summary":"Unresolved feasibility; no diagnostic probes authorized."})
        for name in ("tool_get_plan","tool_get_nutrient_totals","tool_propose_revision","accept","rollback"):
            fn=getattr(core,name)
            def tool(*args,_fn=fn,**kwargs):
                return self.call("tool",_fn,args,kwargs)
            self.patch(core,name,tool)
        for name in ("flag_allergy","store_pending_proposal","commit_accepted_version"):
            fn=getattr(core.plan_store,name)
            def store_tool(*args,_fn=fn,**kwargs):
                return self.call("tool",_fn,args,kwargs)
            self.patch(core.plan_store,name,store_tool)
        loader=pipeline._load_local_qwen_cached
        self.runtime_model=None
        def checked_loader(model_name):
            import time
            from transformers import AutoModelForCausalLM
            was_cached=model_name in pipeline._TORCH_MODEL_CACHE
            load_calls=[]
            original_load=AutoModelForCausalLM.from_pretrained
            def one_load(*args,**kwargs):
                if load_calls:raise RuntimeError("automatic model-loading retry prohibited")
                load_calls.append(True)
                return original_load(*args,**kwargs)
            self.patch(AutoModelForCausalLM,"from_pretrained",one_load)
            load_start=time.perf_counter()
            tokenizer,model=loader(model_name)
            load_ms=(time.perf_counter()-load_start)*1000
            actual=getattr(model.config,"_name_or_path","")
            revision=getattr(model.config,"_commit_hash",None)
            if actual != str(self.config["model_snapshot"]) or (revision and revision != MODEL_REVISION):
                raise ValueError("loaded model identity differs from pinned configuration")
            self.runtime_model={"name_or_path":actual,"revision":revision,
                "class":type(model).__module__+"."+type(model).__qualname__,
                "generation":GENERATION,"weight_hashes":self.config["model_file_hashes"],
                "loader_cache_hit":was_cached,"loader_ms":load_ms,"actual_model_load_calls":len(load_calls),
                "quantization":__import__("json").loads(__import__("json").dumps(
                    getattr(model.config,"quantization_config",{}).to_dict() if hasattr(getattr(model.config,"quantization_config",{}),"to_dict")
                    else getattr(model.config,"quantization_config",{}),default=str)),
                "is_loaded_in_4bit":bool(getattr(model,"is_loaded_in_4bit",False)),
                "parameter_dtypes":sorted({str(v.dtype) for v in model.parameters()}),
                "parameter_devices":sorted({str(v.device) for v in model.parameters()}),
                "hf_device_map":{str(k):str(v) for k,v in getattr(model,"hf_device_map",{}).items()},
                "compute_dtypes":sorted({str(m.compute_dtype) for m in model.modules() if hasattr(m,"compute_dtype")})}
            original_generate=model.generate
            generation_calls=[]
            def measured_generate(*args,**kwargs):
                if generation_calls:raise RuntimeError("automatic generation retry prohibited")
                if any(kwargs.get(k)!=v for k,v in GENERATION.items()):raise ValueError("actual generation configuration mismatch")
                generation_calls.append(True)
                self.runtime_model["actual_generation"]={k:v for k,v in kwargs.items() if k not in {"input_ids","attention_mask"}}
                import torch
                torch.cuda.synchronize()
                generation_start=time.perf_counter()
                generated=original_generate(*args,**kwargs)
                torch.cuda.synchronize()
                self.runtime_model["generation_wall_ms"]=(time.perf_counter()-generation_start)*1000
                input_length=kwargs["input_ids"].shape[1]
                self.runtime_model["generated_tokens"]=int(generated.shape[1]-input_length)
                if self.runtime_model["generated_tokens"]>220:raise ValueError("generated-token budget exceeded")
                return generated
            self.patch(model,"generate",measured_generate)
            return tokenizer,model
        self.patch(pipeline,"_load_local_qwen_cached",checked_loader)
        original=pipeline._run_transformers_backend
        def generate(prompt,config):
            if config.max_new_tokens!=220: raise ValueError("historical generation budget mismatch")
            pinned=str(self.config["model_snapshot"])
            if not pinned.endswith(MODEL_REVISION): raise ValueError("unpinned model")
            return self.call("qwen",original,(prompt,replace(config,model_name=pinned)),{})
        self.patch(pipeline,"_run_transformers_backend",generate)
        return self

    def call(self,kind,fn,args,kwargs):
        self.calls.append({"name":fn.__name__,"args":args,"kwargs":kwargs})
        if kind=="tool" and self.operation.kind=="reference_tool":kind="reference_tool"
        self.sequence+=1
        op=replace(self.operation,operation_id=self.operation.operation_id+"/nested/"+str(self.sequence),
                   kind=kind,solver_budget_seconds=None)
        captured=[]
        def dispatch(**identities):
            result=fn(*args,**kwargs); captured.append(result)
            return {**identities,"backend":callable_identity(fn),"input_digest":digest(repr((args,kwargs))),
                    "result_repr":repr(result),"model_revision":MODEL_REVISION if kind=="qwen" else None,
                    "runtime_model":self.runtime_model if kind=="qwen" else None}
        self.executor.execute(op,dispatch,lambda _:None)
        return captured[0]

    def __exit__(self,*exc):
        for obj,name,original in reversed(self.original): setattr(obj,name,original)
