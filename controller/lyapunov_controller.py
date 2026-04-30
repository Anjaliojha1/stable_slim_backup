"""
controller/lyapunov_controller.py
----------------------------------
Lyapunov-based adaptive controller for Stable-Slim.

Core idea (Lyapunov stability in plain terms):
  - We track two "debts": accuracy debt and energy deficit.
  - If we've been making too many mistakes → pay the accuracy debt by using
    the full model (more accurate, more expensive).
  - If we've been over-spending compute → pay the energy deficit by using
    the early exit (cheaper, fast).
  - Both debts decay over time, so the system self-corrects continuously.

This replaces the static threshold with memory of past behavior.
"""


class LyapunovController:
    def __init__(
        self,
        cost_early: float = 0.3,     # normalized energy cost for early exit
        cost_full: float = 1.0,      # normalized energy cost for full model
        accuracy_decay: float = 0.95, # how fast accuracy debt fades per step
        energy_decay: float = 0.95,  # how fast energy deficit fades per step
        accuracy_penalty: float = 1.0, # how much a wrong prediction adds to debt
    ):
        """
        Args:
            cost_early:        Energy cost weight when early exit is used.
            cost_full:         Energy cost weight when full model is used.
            accuracy_decay:    Multiplicative decay on accuracy_debt each step.
                               Lower = forgets mistakes faster.
            energy_decay:      Multiplicative decay on energy_deficit each step.
                               Lower = forgets energy usage faster.
            accuracy_penalty:  How much a wrong prediction increases accuracy_debt.
        """
        self.cost_early       = cost_early
        self.cost_full        = cost_full
        self.accuracy_decay   = accuracy_decay
        self.energy_decay     = energy_decay
        self.accuracy_penalty = accuracy_penalty

        # Internal Lyapunov state — both start at zero (no debt, no deficit)
        self.accuracy_debt   = 0.0
        self.energy_deficit  = 0.0

        self._step = 0  # tracks how many decisions have been made

    def decide(self) -> str:
        """
        Core Lyapunov decision rule.

        Intuition:
          - accuracy_debt  > energy_deficit → we've been wrong too often
                                             → pay the accuracy debt: use FULL model
          - energy_deficit >= accuracy_debt → we've been spending too much compute
                                             → use EARLY exit to save energy

        Returns:
            "full"  — run the full MobileNetV2
            "early" — stop at the early exit head
        """
        if self.accuracy_debt > self.energy_deficit:
            return "full"
        else:
            return "early"

    def update(self, correct: bool, used_full: bool):
        """
        Update internal state after each inference step.

        Called AFTER a prediction is made. Updates both debts based on:
          - Was the prediction correct?   → affects accuracy_debt
          - Did we use the full model?    → affects energy_deficit

        Args:
            correct:   True if predicted class == ground truth label.
            used_full: True if the full model was run (not early exit).
        """
        # ── Decay both debts (exponential moving average style) ────────────
        self.accuracy_debt  *= self.accuracy_decay
        self.energy_deficit *= self.energy_decay

        # ── Update accuracy debt ───────────────────────────────────────────
        # Wrong prediction → increase debt (we owe better accuracy)
        # Correct prediction → no addition (debt naturally decays away)
        if not correct:
            self.accuracy_debt += self.accuracy_penalty

        # ── Update energy deficit ──────────────────────────────────────────
        # We always spend SOME energy per step; the amount depends on path taken
        energy_spent = self.cost_full if used_full else self.cost_early
        self.energy_deficit += energy_spent

        self._step += 1

    def get_state(self) -> dict:
        """Returns current controller state as a dict (useful for logging)."""
        return {
            "step":            self._step,
            "accuracy_debt":   round(self.accuracy_debt, 4),
            "energy_deficit":  round(self.energy_deficit, 4),
            "current_policy":  self.decide(),
        }