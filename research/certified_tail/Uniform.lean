import Score
import Mathlib.Analysis.SpecialFunctions.Log.Basic

namespace CertifiedTail
open Finset

/-- A window independent of the (finite) history length. A bounds the largest
centered content score relative to a retained witness. -/
theorem uniform_window (A s ε : ℝ) (hs : 0 < s) (he : 0 < ε) :
    ∃ W : ℕ, ∀ w ≥ W, ∀ (k : ℕ) (u : ℕ → ℝ),
      (∀ i ∈ range k, u i ≤ Real.exp (A - s * ↑(w+i))) →
      ∑ i ∈ range k, u i ≤ ε := by
  have hd : 0 < 1 - Real.exp (-s) := sub_pos.mpr (Real.exp_lt_one_iff.mpr (by linarith))
  obtain ⟨W,hw⟩ := exists_nat_gt ((A - Real.log (ε * (1 - Real.exp (-s)))) / s)
  refine ⟨W, ?_⟩
  intro w h k u hu
  have hw' := (div_lt_iff₀ hs).mp (hw.trans_le (Nat.cast_le.mpr h))
  refine (tail_mass_le (Real.exp A) (Real.exp (-s)) w k u (Real.exp_pos _).le
    (Real.exp_pos _).le (by linarith) ?_).trans ?_
  · intro i hi
    rw [← Real.exp_nat_mul, ← Real.exp_add]
    exact (hu i hi).trans (Real.exp_monotone (by linarith))
  · rw [div_le_iff₀ hd, ← Real.exp_nat_mul, ← Real.exp_add]
    exact (Real.exp_le_exp.mpr (show A + (w:ℝ) * -s ≤ Real.log (ε * (1 - Real.exp (-s))) by
      linarith)).trans_eq (Real.exp_log (mul_pos he hd))

#print axioms uniform_window
end CertifiedTail
