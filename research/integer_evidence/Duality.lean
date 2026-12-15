import Mathlib.Analysis.Normed.Module.FiniteDimension
import Mathlib.Analysis.Normed.Module.HahnBanach
import Mathlib.Analysis.Normed.Group.Quotient
import Mathlib.Tactic.Linarith

open Finset

namespace ArithScope.Recovery

/-- Pull a norming functional back from the quotient. It vanishes on the approximation space. -/
private theorem quotientWitness {I : Type} [Fintype I]
    (S : Submodule ℝ (I → ℝ)) (x : I → ℝ) (e : ℝ)
    (he : e = Metric.infDist x (S : Set (I → ℝ))) (hne : e ≠ 0) :
    ∃ g : (I → ℝ) →ₗ[ℝ] ℝ, (∀ y ∈ S, g y = 0) ∧ g x = e ∧
      ∀ y, ‖g y‖ ≤ ‖y‖ := by
  have hx : ‖S.mkQ x‖ = e := by
    rw [he]
    exact QuotientAddGroup.norm_mk (S := S.toAddSubgroup) x
  obtain ⟨f, hf, hfx⟩ := exists_dual_vector ℝ (S.mkQ x) (hx.trans_ne hne)
  refine ⟨f.toLinearMap.comp S.mkQ, ?_, ?_, ?_⟩
  · intro y hy
    change f (S.mkQ y) = 0
    rw [S.mkQ_apply, (Submodule.Quotient.mk_eq_zero S).mpr hy, map_zero]
  · change f (S.mkQ x) = e
    simpa only [RCLike.ofReal_real_eq_id, id_eq, hx] using hfx
  · intro y
    change ‖f (S.mkQ y)‖ ≤ ‖y‖
    refine (f.le_opNorm _).trans ?_
    rw [hf, one_mul]
    exact Submodule.Quotient.norm_mk_le S y

/-- Testing on signs gives the upper bound. Equality on the nonzero residual gives the lower bound. -/
private theorem normingCoefficients {I : Type} [Fintype I]
    (g : (I → ℝ) →ₗ[ℝ] ℝ) (hg : ∀ y, ‖g y‖ ≤ ‖y‖)
    (r : I → ℝ) (hr : 0 < ‖r‖) (hgr : g r = ‖r‖) :
    ∃ w : I → ℝ, (∀ y : I → ℝ, ∑ i, y i * w i = g y) ∧ ∑ i, |w i| = 1 := by
  classical
  let w : I → ℝ := fun i => g (Pi.single i 1)
  have repr (y : I → ℝ) : ∑ i, y i * w i = g y := by
    calc
      _ = ∑ i, g (Pi.single i (y i)) := by
        refine sum_congr rfl fun i _ => ?_
        change y i * g (Pi.single i 1) = _
        rw [← smul_eq_mul, ← map_smul, ← Pi.single_smul, smul_eq_mul, mul_one]
      _ = g y := by rw [← map_sum, univ_sum_single]
  refine ⟨w, repr, le_antisymm ?_ ?_⟩
  · let s : I → ℝ := fun i => if 0 ≤ w i then 1 else -1
    have hs : ‖s‖ ≤ 1 := by
      refine (pi_norm_le_iff_of_nonneg zero_le_one).mpr fun i => ?_
      by_cases h : 0 ≤ w i <;> simp [s, h]
    calc
      _ = ∑ i, s i * w i := by
        refine sum_congr rfl fun i _ => ?_
        by_cases h : 0 ≤ w i
        · simp [s, h, abs_of_nonneg h]
        · simp [s, h, abs_of_neg (lt_of_not_ge h)]
      _ = g s := repr s
      _ ≤ ‖g s‖ := by rw [Real.norm_eq_abs]; exact le_abs_self _
      _ ≤ 1 := (hg s).trans hs
  · apply le_of_mul_le_mul_left _ hr
    rw [mul_one, mul_sum]
    calc
      ‖r‖ = ∑ i, r i * w i := by rw [repr, hgr]
      _ ≤ ∑ i, ‖r‖ * |w i| := by
        refine sum_le_sum fun i _ => (le_abs_self _).trans ?_
        rw [abs_mul, ← Real.norm_eq_abs]
        exact mul_le_mul_of_nonneg_right (norm_le_pi_norm r i) (abs_nonneg _)

/-- Best relative uniform approximation on a finite set, with a dual certificate
when the optimal error is positive. The rows of A must span the constant one. -/
theorem relative_duality {I J : Type} [Fintype I] [Nonempty I] [Fintype J]
    (A : J → I → ℝ) (F : I → ℝ) (hF : ∀ i, 0 < F i)
    (hc : ∃ c : J → ℝ, ∀ i, ∑ j, c j * A j i = 1) :
    ∃ (e : ℝ) (b : J → ℝ), 0 ≤ e ∧ e < 1 ∧
      (∀ i, (1 - e) * F i ≤ ∑ j, b j * A j i) ∧
      (∀ i, (∑ j, b j * A j i) ≤ (1 + e) * F i) ∧
      (e = 0 ∨ ∃ l : I → ℝ, (∀ j, ∑ i, A j i * l i = 0) ∧
        (∑ i, F i * |l i|) = 1 ∧ (∑ i, F i * l i) = e) := by
  classical
  let T : (J → ℝ) →ₗ[ℝ] (I → ℝ) :=
    { toFun := fun b i => (∑ j, b j * A j i) / F i
      map_add' := by
        intro b d
        funext i
        simp only [Pi.add_apply, add_mul, sum_add_distrib, add_div]
      map_smul' := by
        intro a b
        funext i
        simp only [RingHom.id_apply, Pi.smul_apply, smul_eq_mul, mul_assoc, ← mul_sum,
          mul_div_assoc] }
  have hT (b : J → ℝ) (i : I) : T b i = (∑ j, b j * A j i) / F i := rfl
  obtain ⟨y, hy, hbest⟩ := T.range.closed_of_finiteDimensional.exists_infDist_eq_dist
    ⟨0, T.range.zero_mem⟩ (1 : I → ℝ)
  obtain ⟨b, rfl⟩ := LinearMap.mem_range.mp hy
  rw [dist_eq_norm] at hbest
  let r := 1 - T b
  let e := ‖r‖
  -- The constant min F has relative error strictly below one at every coordinate.
  have he : e < 1 := by
    obtain ⟨c, hc⟩ := hc
    obtain ⟨k, _, hk⟩ := univ.exists_min_image F univ_nonempty
    have hmem : T (F k • c) ∈ T.range := ⟨_, rfl⟩
    change ‖1 - T b‖ < 1
    rw [← hbest]
    refine (Metric.infDist_le_dist_of_mem hmem).trans_lt ?_
    rw [dist_eq_norm]
    refine (pi_norm_lt_iff zero_lt_one).mpr fun i => ?_
    rw [Pi.sub_apply, Pi.one_apply, map_smul, Pi.smul_apply, smul_eq_mul, hT, hc,
      ← mul_div_assoc, mul_one, Real.norm_eq_abs]
    have hlo := div_pos (hF k) (hF i)
    have hhi := (div_le_one (hF i)).mpr (hk i (mem_univ i))
    exact abs_lt.mpr ⟨by linarith, by linarith⟩
  have bound (i : I) : |1 - (∑ j, b j * A j i) / F i| ≤ e := by
    rw [← Real.norm_eq_abs, ← hT]
    exact norm_le_pi_norm r i
  refine ⟨e, b, norm_nonneg _, he, ?_, ?_, ?_⟩
  · intro i
    apply (le_div_iff₀ (hF i)).mp
    linarith only [(abs_le.mp (bound i)).2]
  · intro i
    apply (div_le_iff₀ (hF i)).mp
    linarith only [(abs_le.mp (bound i)).1]
  by_cases hz : e = 0
  · exact Or.inl hz
  right
  obtain ⟨g, hg, h1, hcontract⟩ := quotientWitness T.range 1 e hbest.symm hz
  have hgr : g r = ‖r‖ := by
    change g (1 - T b) = e
    rw [map_sub, hg (T b) ⟨b, rfl⟩, sub_zero, h1]
  obtain ⟨w, repr, hw⟩ := normingCoefficients g hcontract r
    (lt_of_le_of_ne (norm_nonneg _) (Ne.symm hz)) hgr
  -- Undo the coordinate scaling to obtain an annihilator of the original rows.
  refine ⟨fun i => w i / F i, ?_, ?_, ?_⟩
  · intro j
    have hj := hg (T (Pi.single j 1)) ⟨_, rfl⟩
    rw [← repr] at hj
    refine Eq.trans (sum_congr rfl fun i _ => ?_) hj
    rw [hT]
    simp only [Pi.single_apply, ite_mul, one_mul, zero_mul, Fintype.sum_ite_eq']
    rw [div_mul_eq_mul_div, mul_div_assoc]
  · refine Eq.trans (sum_congr rfl fun i _ => ?_) hw
    rw [abs_div, abs_of_pos (hF i), mul_div_cancel₀ _ (hF i).ne']
  · refine Eq.trans (sum_congr rfl fun i _ => ?_) ((repr 1).trans h1)
    rw [mul_div_cancel₀ _ (hF i).ne', Pi.one_apply, one_mul]

#print axioms relative_duality

end ArithScope.Recovery
