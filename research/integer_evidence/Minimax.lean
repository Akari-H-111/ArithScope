import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
# Scalar approximation with relative errors in the masses

Exploratory proof. Lean checks the exact algebra on the local Apple M2 CPU.
The proof needs no GPU computation, so we use no Colab runtime.
-/

namespace ArithScope.IntegerEvidence.Minimax

open Finset

variable {ι : Type*} [Fintype ι]

/-- Use `Fin n` for the indices of a list of length `n`. Positions may repeat. -/
noncomputable def mean (w v : ι → ℝ) : ℝ :=
  (∑ i, w i * v i) / ∑ i, w i

private theorem mean_neg (w v : ι → ℝ) :
    mean w (fun i => -v i) = -mean w v := by
  simp only [mean, mul_neg, sum_neg_distrib, neg_div]

private theorem mean_le_one {g v : ι → ℝ} (hg : ∀ i, 0 ≤ g i)
    (hG : 0 < ∑ i, g i) (hv : ∀ i, v i ≤ 1) : mean g v ≤ 1 := by
  apply (div_le_iff₀ hG).2
  rw [one_mul]
  exact sum_le_sum fun i _ => mul_le_of_le_one_right (hg i) (hv i)

/-- Weight the two mass inequalities by (1 + v)(1 - x) and (1 - v)(1 + x). -/
private theorem pointwise {e f g v x : ℝ}
    (hl : (1 - e) * f ≤ g) (hu : g ≤ (1 + e) * f)
    (hv : -1 ≤ v ∧ v ≤ 1) (hx : -1 ≤ x ∧ x ≤ 1) :
    (1 + e * x) * (f * v) - (x + e) * f ≤ g * v - x * g := by
  have a := mul_le_mul_of_nonneg_right hl
    (mul_nonneg (show 0 ≤ 1 + v by linarith [hv.1]) (sub_nonneg.mpr hx.2))
  have b := mul_le_mul_of_nonneg_right hu
    (mul_nonneg (sub_nonneg.mpr hv.2) (show 0 ≤ 1 + x by linarith [hx.1]))
  linarith only [a, b]

private theorem upper {e : ℝ} {f g v : ι → ℝ} (he : 0 ≤ e) (he' : e < 1)
    (hF : 0 < ∑ i, f i) (hg : ∀ i, 0 ≤ g i) (hG : 0 < ∑ i, g i)
    (hl : ∀ i, (1 - e) * f i ≤ g i) (hu : ∀ i, g i ≤ (1 + e) * f i)
    (hv : ∀ i, -1 ≤ v i ∧ v i ≤ 1) :
    mean f v - (1 - e ^ 2) * mean g v ≤ e := by
  let x := mean g v
  have hx : -1 ≤ x ∧ x ≤ 1 := by
    refine ⟨?_, mean_le_one hg hG (fun i => (hv i).2)⟩
    have h := mean_le_one (v := fun i => -v i) hg hG
      (fun i => by linarith [(hv i).1])
    rw [mean_neg] at h
    exact neg_le.mp h
  -- The terms g i * (v i - x) sum to zero by the definition of x.
  have h := sum_le_sum (s := univ) fun i _ => pointwise (hl i) (hu i) (hv i) hx
  have hzero : x * (∑ i, g i) = ∑ i, g i * v i := div_mul_cancel₀ _ hG.ne'
  simp only [sum_sub_distrib, ← mul_sum, hzero, sub_self] at h
  have hmean : (1 + e * x) * mean f v ≤ x + e := by
    apply le_of_mul_le_mul_right _ hF
    rw [mul_assoc, show mean f v * (∑ i, f i) = ∑ i, f i * v i from
      div_mul_cancel₀ _ hF.ne']
    exact sub_nonpos.mp h
  have hpos : 0 < 1 + e * x := by linarith [mul_le_mul_of_nonneg_left hx.1 he]
  -- The tangent bound exceeds x + e by e * (1 - e²) * x² after clearing 1 + e*x.
  have hscale : 0 ≤ 1 - e ^ 2 := by
    linarith only [mul_nonneg (sub_nonneg.mpr he'.le) (show 0 ≤ 1 + e by linarith)]
  have hgap := mul_nonneg (mul_nonneg he hscale) (sq_nonneg x)
  change mean f v - (1 - e ^ 2) * x ≤ e
  apply le_of_mul_le_mul_left _ hpos
  linarith only [hmean, hgap]

/-- The scaled mean of the approximate masses has absolute error at most e. -/
theorem scalar_approximation {e : ℝ} {f g v : ι → ℝ} (he : 0 ≤ e) (he' : e < 1)
    (hf : ∀ i, 0 ≤ f i) (hF : 0 < ∑ i, f i)
    (hl : ∀ i, (1 - e) * f i ≤ g i) (hu : ∀ i, g i ≤ (1 + e) * f i)
    (hv : ∀ i, -1 ≤ v i ∧ v i ≤ 1) :
    |mean f v - (1 - e ^ 2) * mean g v| ≤ e := by
  have hg : ∀ i, 0 ≤ g i := fun i =>
    (mul_nonneg (sub_nonneg.mpr he'.le) (hf i)).trans (hl i)
  have hG : 0 < ∑ i, g i := by
    have h := mul_pos (sub_pos.mpr he') hF
    rw [mul_sum] at h
    exact h.trans_le (sum_le_sum fun i _ => hl i)
  refine abs_le.mpr ⟨?_, upper he he' hF hg hG hl hu hv⟩
  have h := upper (v := fun i => -v i) he he' hF hg hG hl hu
    (fun i => by constructor <;> linarith [(hv i).1, (hv i).2])
  rw [mean_neg, mean_neg] at h
  linarith only [h]

#print axioms scalar_approximation

/-- Any decoder that sees only g and v incurs error at least e on some
admissible pair of positions. Both targets use the same g and v. -/
theorem two_point_lower_bound {e : ℝ} (he : 0 ≤ e) (he' : e < 1)
    (decode : (Bool → ℝ) → (Bool → ℝ) → ℝ) :
    ∃ f g v : Bool → ℝ,
      (∀ i, 0 < f i) ∧ (0 < ∑ i, f i) ∧
      (∀ i, (1 - e) * f i ≤ g i) ∧ (∀ i, g i ≤ (1 + e) * f i) ∧
      (∀ i, -1 ≤ v i ∧ v i ≤ 1) ∧ e ≤ |mean f v - decode g v| := by
  let f := fun (s i : Bool) => if i = s then 1 + e else 1 - e
  let g := fun (_ : Bool) => 1 - e ^ 2
  let v := fun (i : Bool) => if i then (1 : ℝ) else -1
  have plus : 0 < 1 + e := by linarith
  have minus := sub_pos.mpr he'
  have hf (s i : Bool) : 0 < f s i := by
    unfold f
    split <;> assumption
  have hsum (s : Bool) : ∑ i, f s i = 2 := by
    cases s <;> simp [f] <;> ring
  have hmean (s : Bool) : mean (f s) v = if s then e else -e := by
    rw [mean, hsum, div_eq_iff (by norm_num : (2 : ℝ) ≠ 0)]
    cases s <;> simp [f, v] <;> ring
  have herr : ∃ s, e ≤ |mean (f s) v - decode g v| := by
    by_cases hd : 0 ≤ decode g v
    · refine ⟨false, ?_⟩
      rw [hmean, if_neg (by decide : false ≠ true)]
      exact le_trans (by linarith : e ≤ -(-e - decode g v)) (neg_le_abs _)
    · refine ⟨true, ?_⟩
      rw [hmean, if_pos rfl]
      exact le_trans (by linarith : e ≤ e - decode g v) (le_abs_self _)
  obtain ⟨s, hs⟩ := herr
  refine ⟨f s, g, v, hf s, by rw [hsum]; norm_num, ?_, ?_, ?_, hs⟩
  · intro i
    unfold f g
    split <;> linarith only [mul_nonneg he minus.le]
  · intro i
    unfold f g
    split <;> linarith only [mul_nonneg he plus.le]
  · intro i
    cases i <;> norm_num [v]

#print axioms two_point_lower_bound

end ArithScope.IntegerEvidence.Minimax
