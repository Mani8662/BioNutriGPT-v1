"""Failure-inclusive schedule. Driver supplies actual state transitions and independent evidence.
No participant selection or inference occurs during import.
"""
from copy import deepcopy
from dataclasses import asdict
from e6_contracts import ARMS, FAMILIES, digest
from e6_scenarios import make_balanced_scenarios
from e6_statistics import Outcome, adult_scores, paired_effects

class PilotRunner:
    def __init__(self, executor, driver):
        self.executor,self.driver=executor,driver

    def run(self, participant_ids):
        if frozenset(participant_ids)!=self.executor.participants:
            raise ValueError("runner cohort differs from authorized manifest")
        outcomes=[]
        for index,pid in enumerate(participant_ids):
            scenarios=make_balanced_scenarios(pid,index)
            # One actual solve per optimizer, including its failure record.
            nominal=self.driver.initial(pid,"A")
            robust=self.driver.initial(pid,"B")
            initial={"A":nominal,"C":nominal,"B":robust,"D":robust}
            references=self.driver.references(pid,scenarios,deepcopy(nominal))
            for arm in ARMS:
                for scenario in scenarios:
                    traces=[]
                    final=None
                    for turn in range(len(scenario.actions)):
                        snapshot=deepcopy(references[(scenario.family,turn)])
                        final,trace=self._turn(pid,arm,"controlled",scenario,turn,snapshot)
                        traces.append(trace)
                    outcomes.append(self.driver.outcome(pid,arm,"controlled",scenario.family,
                                                        nominal,final,traces))
                state=deepcopy(initial[arm]); traces=[]
                for scenario in scenarios:
                    for turn in range(len(scenario.actions)):
                        state,trace=self._turn(pid,arm,"autonomous",scenario,turn,state)
                        traces.append(trace)
                outcomes.append(self.driver.outcome(pid,arm,"autonomous",None,initial[arm],state,traces))
        for track in ("controlled","autonomous"):
            adult_scores(outcomes,track,expected_adults=len(participant_ids))
        self.executor._append({"event":"outcomes","records":[asdict(o) for o in outcomes]})
        return outcomes

    def _turn(self,pid,arm,track,scenario,turn,state):
        before=deepcopy(state)
        try:
            if state is None:
                result,trace=None,{"status":"initial_or_reference_failure"}
            else:
                result,trace=self.driver.turn(pid,arm,track,scenario,turn,state)
        except (KeyboardInterrupt,SystemExit):
            raise
        except Exception as error:
            result,trace=before,{"status":"failed","classification":"verification_failure",
                                 "escaped_violation":True,"error_type":type(error).__name__}
        self.executor._append({"event":"turn","participant":pid,"arm":arm,"track":track,
            "family":scenario.family,"turn":turn,"trace":trace})
        return result,trace
