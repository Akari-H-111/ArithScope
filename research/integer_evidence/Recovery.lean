import Minimax
import Mathlib.Analysis.Normed.Module.HahnBanach

namespace ArithScope.Recovery

open Finset
open ArithScope.IntegerEvidence.Minimax

variable {I J : Type} [Fintype I] [Fintype J]
variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

noncomputable section

abbrev Data (J V : Type*) := (J → ℝ) × (J → V)

def observations (A : J → I → ℝ) (w : I → ℝ) (v : I → V) : Data J V :=
  (fun j => ∑ i, A j i * w i, fun j => ∑ i, (A j i * w i) • v i)

def target (F w : I → ℝ) (v : I → V) : V :=
  (∑ i, F i * w i)⁻¹ • ∑ i, (F i * w i) • v i

def scaledRatio (e : ℝ) (b : J → ℝ) (x : Data J V) : V :=
  (1 - e ^ 2) • ((∑ j, b j * x.1 j)⁻¹ • ∑ j, b j • x.2 j)

def mixture (A : J → I → ℝ) (b : J → ℝ) (i : I) : ℝ := ∑ j, b j * A j i

def Fits (A : J → I → ℝ) (F : I → ℝ) (e : ℝ) : Prop :=
  ∃ b : J → ℝ, ∀ i, |mixture A b i / F i - 1| ≤ e

def UniformError (A : J → I → ℝ) (F : I → ℝ) (decode : Data J V → V) (e : ℝ) : Prop :=
  ∀ (w : I → ℝ) (v : I → V), (∀ i, 0 ≤ w i) → 0 < ∑ i, F i * w i →
    (∀ i, ‖v i‖ ≤ 1) → ‖target F w v - decode (observations A w v)‖ ≤ e

theorem scaledRatio_eq (A : J → I → ℝ) (e : ℝ) (b : J → ℝ) (w : I → ℝ) (v : I → V) :
    scaledRatio e b (observations A w v) = (1 - e ^ 2) • target (mixture A b) w v := by
  have h (i : I) : mixture A b i * w i = ∑ j, b j * (A j i * w i) := by
    simp only [mixture, sum_mul, mul_assoc]
  simp only [scaledRatio, observations, target, h, mul_sum, smul_sum, sum_smul, mul_smul]
  rw [sum_comm (γ := J) (α := I), sum_comm (γ := J) (α := I)]

private theorem map_target (f : V →L[ℝ] ℝ) (F w : I → ℝ) (v : I → V) :
    f (target F w v) = mean (fun i => F i * w i) (fun i => f (v i)) := by
  simp only [target, map_smul, map_sum, smul_eq_mul, mean, div_eq_inv_mul]

theorem decoder_upper (A : J → I → ℝ) (F : I → ℝ) (hF : ∀ i, 0 < F i)
    {e : ℝ} (he : 0 ≤ e) (he1 : e < 1) (b : J → ℝ)
    (hl : ∀ i, (1 - e) * F i ≤ mixture A b i)
    (hu : ∀ i, mixture A b i ≤ (1 + e) * F i) :
    UniformError A F (scaledRatio (V := V) e b) e := by
  intro w v hw htot hv
  rw [scaledRatio_eq]
  obtain ⟨f, hf, hnorm⟩ := exists_dual_vector'' ℝ
    (target F w v - (1 - e ^ 2) • target (mixture A b) w v)
  have hval (i : I) : -1 ≤ f (v i) ∧ f (v i) ≤ 1 := by
    apply abs_le.mp
    simpa only [Real.norm_eq_abs, one_mul] using
      (f.le_of_opNorm_le hf (v i)).trans (mul_le_mul_of_nonneg_left (hv i) zero_le_one)
  have h := scalar_approximation (e := e) (v := fun i => f (v i))
    (f := fun i => F i * w i) (g := fun i => mixture A b i * w i)
    he he1 (fun i => mul_nonneg (hF i).le (hw i)) htot
    (fun i => by rw [← mul_assoc]; exact mul_le_mul_of_nonneg_right (hl i) (hw i))
    (fun i => by rw [← mul_assoc (1 + e)]; exact mul_le_mul_of_nonneg_right (hu i) (hw i)) hval
  rw [← map_target, ← map_target, ← smul_eq_mul, ← map_smul, ← map_sub] at h
  rw [hnorm] at h
  simpa using h

private theorem unit_vector (V : Type*) [NormedAddCommGroup V] [NormedSpace ℝ V] [Nontrivial V] :
    ∃ u : V, ‖u‖ = 1 := by
  obtain ⟨x, hx⟩ := exists_ne (0 : V)
  exact ⟨‖x‖⁻¹ • x, by rw [norm_smul, norm_inv, Real.norm_of_nonneg (norm_nonneg _),
    inv_mul_cancel₀ (norm_ne_zero_iff.mpr hx)]⟩

omit [Fintype J] in
theorem decoder_lower [Nontrivial V] (A : J → I → ℝ) (F : I → ℝ)
    {e r : ℝ} (he : 0 ≤ e) (l : I → ℝ)
    (hzero : ∀ j, ∑ i, A j i * l i = 0)
    (hmass : ∑ i, F i * |l i| = 1) (hdual : ∑ i, F i * l i = e)
    (decode : Data J V → V) (hr : UniformError A F decode r) : e ≤ r := by
  obtain ⟨u, hu⟩ := unit_vector V
  let w := fun i => |l i|
  let v := fun i => if l i < 0 then -u else u
  have hv (i : I) : ‖v i‖ ≤ 1 := by
    unfold v
    split <;> simp [hu]
  have hvw (i : I) (z : ℝ) : (z * w i) • v i = (z * l i) • u := by
    unfold v w
    split
    · rename_i h
      simp [abs_of_neg h]
    · rename_i h
      rw [abs_of_nonneg (le_of_not_gt h)]
  have hz (j : J) : (∑ i, (A j i * w i) • v i) = 0 := by
    simp_rw [hvw, ← sum_smul, hzero, zero_smul]
  have hp : 0 < ∑ i, F i * w i := hmass.symm ▸ zero_lt_one
  have same : observations A w (-v) = observations A w v := by
    simp only [observations, Pi.neg_apply, smul_neg, sum_neg_distrib, hz, neg_zero]
  have pos : target F w v = e • u := by
    unfold target
    simp_rw [hvw, ← sum_smul, hdual]
    rw [show ∑ i, F i * w i = 1 from hmass, inv_one, one_smul]
  have neg : target F w (-v) = -(e • u) := by
    rw [← pos]
    simp [target]
  have hp' := hr w v (fun i => abs_nonneg _) hp hv
  have hn' := hr w (-v) (fun i => abs_nonneg _) hp (fun i => by simpa using hv i)
  rw [same, neg] at hn'
  rw [pos] at hp'
  have h := (norm_sub_le (e • u - decode (observations A w v))
    (-(e • u) - decode (observations A w v))).trans (add_le_add hp' hn')
  rw [sub_sub_sub_cancel_right, sub_neg_eq_add, ← two_smul ℝ, norm_smul, norm_smul,
    Real.norm_of_nonneg he, hu, Real.norm_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)] at h
  linarith

def DualValue (A : J → I → ℝ) (F : I → ℝ) (r : ℝ) : Prop :=
  ∃ l : I → ℝ, (∀ j, ∑ i, A j i * l i = 0) ∧
    (∑ i, F i * |l i|) = 1 ∧ (∑ i, F i * l i) = r

variable [Nonempty I]

def Attainable (A : J → I → ℝ) (F : I → ℝ) (V : Type*) [NormedAddCommGroup V]
    [NormedSpace ℝ V] (r : ℝ) : Prop :=
  ∃ decode : Data J V → V, UniformError A F decode r

omit [Fintype J] in
theorem error_nonneg (A : J → I → ℝ) (F : I → ℝ) (hF : ∀ i, 0 < F i)
    {r : ℝ} {decode : Data J V → V} (hr : UniformError A F decode r) : 0 ≤ r := by
  have hsum : 0 < ∑ i, F i * 1 := by
    exact sum_pos (fun i _ => mul_pos (hF i) zero_lt_one) univ_nonempty
  exact le_trans (norm_nonneg _) (hr (fun _ => 1) (fun _ => 0) (fun _ => zero_le_one)
    hsum (fun _ => by simp))

theorem sharp_from_witness (V : Type*) [NormedAddCommGroup V] [NormedSpace ℝ V] [Nontrivial V]
    (A : J → I → ℝ) (F : I → ℝ) (hF : ∀ i, 0 < F i) {e : ℝ} {b : J → ℝ}
    (he : 0 ≤ e) (he1 : e < 1)
    (hl : ∀ i, (1 - e) * F i ≤ mixture A b i)
    (hu : ∀ i, mixture A b i ≤ (1 + e) * F i)
    (hd : e = 0 ∨ DualValue A F e) :
    UniformError A F (scaledRatio (V := V) e b) e ∧
    IsLeast {r | Attainable A F V r} e ∧
    IsLeast {r | Fits A F r} e ∧
    IsGreatest {r | r = 0 ∨ DualValue A F r} e := by
  have upper := decoder_upper (V := V) A F hF he he1 b hl hu
  have least : IsLeast {r | Attainable A F V r} e := by
    refine ⟨⟨scaledRatio e b, upper⟩, ?_⟩
    rintro r ⟨decode, hr⟩
    rcases hd with hz | ⟨l, ha, hm, hv⟩
    · exact hz ▸ error_nonneg A F hF hr
    exact decoder_lower A F he l ha hm hv decode hr
  refine ⟨upper, least, ⟨⟨b, ?_⟩, ?_⟩, ⟨hd, ?_⟩⟩
  · intro i
    apply abs_le.mpr
    constructor
    · rw [le_sub_iff_add_le, neg_add_eq_sub, le_div_iff₀ (hF i)]
      exact hl i
    · rw [sub_le_iff_le_add, add_comm e, div_le_iff₀ (hF i)]
      exact hu i
  · rintro r ⟨c, hc⟩
    by_cases h : r < 1
    · have hr := le_trans (abs_nonneg _) (hc (Classical.arbitrary I))
      apply least.2
      refine ⟨scaledRatio r c, decoder_upper A F hF hr h c ?_ ?_⟩
      · intro i
        have l := (abs_le.mp (hc i)).1
        rwa [le_sub_iff_add_le, neg_add_eq_sub, le_div_iff₀ (hF i)] at l
      · intro i
        have u := (abs_le.mp (hc i)).2
        rwa [sub_le_iff_le_add, add_comm r, div_le_iff₀ (hF i)] at u
    exact he1.le.trans (le_of_not_gt h)
  · rintro r (hz | ⟨l, ha, hm, hv⟩)
    · exact hz ▸ he
    rcases le_total r 0 with h | h
    · exact h.trans he
    exact decoder_lower A F h l ha hm hv _ upper

#print axioms scaledRatio_eq
#print axioms decoder_upper
#print axioms decoder_lower
#print axioms sharp_from_witness

end
end ArithScope.Recovery
