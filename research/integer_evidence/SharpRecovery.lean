import Duality
import Recovery

namespace ArithScope.Recovery

open Finset

/-- The best relative approximation, optimal recovery radius over all decoders, and
normalized dual maximum agree. The zero candidate covers a trivial kernel. -/
theorem sharp_recovery {I J : Type} [Fintype I] [Nonempty I] [Fintype J]
    (V : Type*) [NormedAddCommGroup V] [NormedSpace ℝ V] [Nontrivial V]
    (A : J → I → ℝ) (F : I → ℝ) (hF : ∀ i, 0 < F i)
    (hc : ∃ c : J → ℝ, ∀ i, ∑ j, c j * A j i = 1) :
    ∃ (e : ℝ) (b : J → ℝ), 0 ≤ e ∧ e < 1 ∧
      (∀ i, |mixture A b i / F i - 1| ≤ e) ∧
      UniformError A F (scaledRatio (V := V) e b) e ∧
      IsLeast {r | Attainable A F V r} e ∧
      IsLeast {r | Fits A F r} e ∧
      IsGreatest {r | r = 0 ∨ DualValue A F r} e := by
  obtain ⟨e, b, he, he1, hl, hu, hd⟩ := relative_duality A F hF hc
  refine ⟨e, b, he, he1, ?_, sharp_from_witness V A F hF he he1 hl hu hd⟩
  intro i
  apply abs_le.mpr
  constructor
  · rw [le_sub_iff_add_le, neg_add_eq_sub, le_div_iff₀ (hF i)]
    exact hl i
  · rw [sub_le_iff_le_add, add_comm e, div_le_iff₀ (hF i)]
    exact hu i

#print axioms sharp_recovery

def RatioValue {I J : Type} [Fintype I] (A : J → I → ℝ) (F : I → ℝ) (r : ℝ) : Prop :=
  ∃ l : I → ℝ, l ≠ 0 ∧ (∀ j, ∑ i, A j i * l i = 0) ∧
    |∑ i, F i * l i| / (∑ i, F i * |l i|) = r

theorem ratio_maximum {I J : Type} [Fintype I] (A : J → I → ℝ) (F : I → ℝ)
    (hF : ∀ i, 0 < F i) {e : ℝ}
    (hd : IsGreatest {r | r = 0 ∨ DualValue A F r} e) :
    IsGreatest {r | r = 0 ∨ RatioValue A F r} e := by
  have he : 0 ≤ e := hd.2 (Or.inl rfl)
  constructor
  · rcases hd.1 with hz | ⟨l, ha, hm, hv⟩
    · exact Or.inl hz
    right
    have hn : l ≠ 0 := by
      rintro rfl
      simp at hm
    exact ⟨l, hn, ha, by rw [hv, hm, div_one, abs_of_nonneg he]⟩
  · rintro r (hz | ⟨l, hn, ha, rfl⟩)
    · exact hz ▸ he
    have hp : 0 < ∑ i, F i * |l i| := by
      obtain ⟨i, hi⟩ := Function.ne_iff.mp hn
      exact sum_pos' (fun j _ => mul_nonneg (hF j).le (abs_nonneg _))
        ⟨i, mem_univ i, mul_pos (hF i) (abs_pos.mpr hi)⟩
    have sum_div (f : I → ℝ) (x : ℝ) : (∑ i, f i) / x = ∑ i, f i / x := by
      simp only [div_eq_mul_inv, sum_mul]
    have bound (u : I → ℝ) (hu : ∀ j, ∑ i, A j i * u i = 0)
        (hm : 0 < ∑ i, F i * |u i|) :
        (∑ i, F i * u i) / (∑ i, F i * |u i|) ≤ e := by
      apply hd.2
      right
      refine ⟨fun i => u i / ∑ k, F k * |u k|, ?_, ?_, ?_⟩
      · intro j
        simp_rw [← mul_div_assoc, ← sum_div, hu, zero_div]
      · simp_rw [abs_div, abs_of_pos hm, ← mul_div_assoc, ← sum_div, div_self hm.ne']
      · simp_rw [← mul_div_assoc, ← sum_div]
    rw [← abs_of_pos hp, ← abs_div]
    apply abs_le.mpr
    refine ⟨?_, bound l ha hp⟩
    have hn' := bound (-l) (by intro j; simp [mul_neg, sum_neg_distrib, ha]) (by simpa using hp)
    simp only [Pi.neg_apply, mul_neg, sum_neg_distrib, abs_neg, neg_div] at hn'
    exact neg_le.mp hn'

#print axioms ratio_maximum

end ArithScope.Recovery
