import SharpRecovery
import Mathlib.Tactic.FieldSimp
namespace ArithScope.Recovery
open Finset
noncomputable section
variable {I J : Type} [Fintype I] [Fintype J]
variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

def robust (A : J → I → ℝ) (F : I → ℝ) (δ : ℝ) (decode : Data J V → V) (r : ℝ) :=
  ∀ U : I → ℝ, (∀ i, (1-δ)*F i ≤ U i ∧ U i ≤ (1+δ)*F i) → UniformError A U decode r

def radius (e δ : ℝ) := (e+δ)/(1+e*δ)
def adjust (e δ : ℝ) := (1-δ^2)/(1+e*δ)

theorem robust_upper (A : J → I → ℝ) (F : I → ℝ) (b : J → ℝ)
    (hf : ∀ i, 0 < F i) {e δ : ℝ} (he : 0 ≤ e) (he' : e < 1)
    (hd : 0 ≤ δ) (hd' : δ < 1)
    (hl : ∀ i, (1-e)*F i ≤ mixture A b i)
    (hu : ∀ i, mixture A b i ≤ (1+e)*F i) :
    robust A F δ (scaledRatio (V := V) (radius e δ) (adjust e δ • b)) (radius e δ) := by
  intro U h
  have hp : 0 < 1 + e*δ := by positivity
  have ha : 0 < adjust e δ := div_pos (by nlinarith) hp
  have hr : 0 ≤ radius e δ := div_nonneg (by positivity) hp.le
  have hr' : radius e δ < 1 := (div_lt_one hp).mpr (by nlinarith)
  have eq (i : I) : mixture A (adjust e δ • b) i = adjust e δ * mixture A b i := by
    simp only [mixture, Pi.smul_apply, smul_eq_mul, mul_assoc, ← mul_sum]
  apply decoder_upper A U (fun i => (mul_pos (sub_pos.mpr hd') (hf i)).trans_le (h i).1) hr hr'
  · intro i
    rw [eq]
    refine le_trans (mul_le_mul_of_nonneg_left (h i).2 (sub_nonneg.mpr hr'.le)) ?_
    refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_left (hl i) ha.le)
    unfold radius adjust
    field_simp
    ring
  · intro i
    rw [eq]
    refine le_trans (mul_le_mul_of_nonneg_left (hu i) ha.le) ?_
    refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_left (h i).1 (by linarith))
    unfold radius adjust
    field_simp
    ring

omit [Fintype J] in
theorem robust_lower [Nontrivial V] (A : J → I → ℝ) (F : I → ℝ)
    (hf : ∀ i, 0 < F i) {e δ r : ℝ} (he : 0 ≤ e) (hd : 0 ≤ δ)
    (dual : DualValue A F e) (decode : Data J V → V) (h : robust A F δ decode r) :
    radius e δ ≤ r := by
  obtain ⟨l,hz,hm,hv⟩ := dual
  let U := fun i => if l i < 0 then (1-δ)*F i else (1+δ)*F i
  have hU (i : I) : (1-δ)*F i ≤ U i ∧ U i ≤ (1+δ)*F i := by
    unfold U
    have hi := mul_le_mul_of_nonneg_right (by linarith : 1-δ ≤ 1+δ) (hf i).le
    split <;> exact ⟨by first | exact hi | rfl, by first | exact hi | rfl⟩
  have m (i : I) : U i * |l i| = F i * |l i| + δ * (F i * l i) := by
    unfold U
    split
    · rename_i hlt; rw [abs_of_neg hlt]; ring
    · rename_i hge; rw [abs_of_nonneg (le_of_not_gt hge)]; ring
  have v (i : I) : U i * l i = F i * l i + δ * (F i * |l i|) := by
    unfold U
    split
    · rename_i hlt; rw [abs_of_neg hlt]; ring
    · rename_i hge; rw [abs_of_nonneg (le_of_not_gt hge)]; ring
  let c := (1 + e * δ)⁻¹
  have hc : 0 < c := by unfold c; positivity
  refine decoder_lower A U (e := radius e δ) (by unfold radius; positivity)
    (fun i => l i * c) ?_ ?_ ?_ decode (h U hU)
  · intro j
    simp_rw [← mul_assoc, ← sum_mul, hz, zero_mul]
  · simp_rw [abs_mul, abs_of_pos hc, ← mul_assoc, ← sum_mul, m]
    rw [sum_add_distrib, ← mul_sum, hm, hv, mul_comm δ]
    exact mul_inv_cancel₀ (by positivity)
  · simp_rw [← mul_assoc, ← sum_mul, v]
    rw [sum_add_distrib, ← mul_sum, hm, hv, mul_one]
    exact (div_eq_mul_inv _ _).symm

theorem robust_minimax (V : Type*) [NormedAddCommGroup V] [NormedSpace ℝ V] [Nontrivial V]
    (A : J → I → ℝ) (F : I → ℝ) (b : J → ℝ)
    (hf : ∀ i, 0 < F i) {e δ : ℝ} (he : 0 ≤ e) (he' : e < 1)
    (hd : 0 ≤ δ) (hd' : δ < 1)
    (hl : ∀ i, (1-e)*F i ≤ mixture A b i)
    (hu : ∀ i, mixture A b i ≤ (1+e)*F i) (dual : DualValue A F e) :
    IsLeast {r | ∃ d : Data J V → V, robust A F δ d r} (radius e δ) := by
  refine ⟨⟨_, robust_upper A F b hf he he' hd hd' hl hu⟩, ?_⟩
  rintro r ⟨decode,hr⟩
  exact robust_lower A F hf he hd dual decode hr

#print axioms robust_minimax
theorem content_recovery [Nonempty I] (V : Type*) [NormedAddCommGroup V]
    [NormedSpace ℝ V] [Nontrivial V] (A : J → I → ℝ) (F : I → ℝ)
    (hf : ∀ i, 0 < F i) (hc : ∃ c : J → ℝ, ∀ i, ∑ j, c j * A j i = 1)
    (missing : ¬Fits A F 0) {δ : ℝ} (hd : 0 ≤ δ) (hd' : δ < 1) :
    ∃ e : ℝ, 0 < e ∧ e < 1 ∧ IsLeast {r | Fits A F r} e ∧
      IsLeast {r | ∃ d : Data J V → V, robust A F δ d r} (radius e δ) := by
  obtain ⟨e, b, he, he', hl, hu, dual⟩ := relative_duality A F hf hc
  obtain ⟨_, _, fit, _⟩ := sharp_from_witness V A F hf he he' hl hu dual
  have hn : e ≠ 0 := fun hz => missing (hz ▸ (show Fits A F e from fit.1))
  exact ⟨e, lt_of_le_of_ne he (Ne.symm hn), he', fit,
    robust_minimax V A F b hf he he' hd hd' hl hu (dual.resolve_left hn)⟩

#print axioms content_recovery
end
end ArithScope.Recovery
