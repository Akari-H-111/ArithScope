import Mathlib.Analysis.Normed.Module.HahnBanach
import Mathlib.Algebra.BigOperators.Module
import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open Finset
namespace Tilt
variable {I : Type} [Fintype I]

theorem variance_ratio (p r : I → ℝ) (hp : ∀ i, 0 ≤ p i) (hs : ∑ i, p i = 1)
    (m δ : ℝ) (hm : ∑ i, p i * r i = m) (hd : δ < 1) (hn : 0 ≤ δ)
    (hb : ∀ i, |r i - 1| ≤ δ) :
    (1-δ^2) * (∑ i, p i * (r i - m)^2) ≤ δ^2 * m^2 := by
  have h (i : I) :
      p i * (r i - m)^2 ≤ p i * (δ^2 - 1 + m^2) + (2-2*m) * (p i * r i) := by
    have t := pow_le_pow_left₀ (abs_nonneg _) (hb i) 2
    rw [sq_abs] at t
    linarith only [mul_le_mul_of_nonneg_left t (hp i)]
  have t := sum_le_sum (s := univ) fun i _ => h i
  rw [sum_add_distrib, ← sum_mul, ← mul_sum, hs, hm] at t
  have he : 0 ≤ 1-δ^2 := by nlinarith
  linarith only [mul_le_mul_of_nonneg_left t he, sq_nonneg (m - (1-δ^2))]

theorem vector_gate {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (p r : I → ℝ) (v : I → V) (z : V) (hp : ∀ i, 0 ≤ p i) (hs : ∑ i, p i = 1)
    (m δ : ℝ) (hm : ∑ i, p i * r i = m) (hd : δ < 1) (hn : 0 ≤ δ)
    (hb : ∀ i, |r i - 1| ≤ δ) :
    (1-δ^2) * ‖∑ i, (p i * (r i - m)) • (v i - z)‖^2 ≤
      δ^2 * m^2 * ∑ i, p i * ‖v i - z‖^2 := by
  have hnorm := norm_sum_le univ (fun i => (p i * (r i - m)) • (v i - z))
  have h := sum_sq_le_sum_mul_sum_of_sq_le_mul univ
    (r := fun i => ‖(p i * (r i - m)) • (v i - z)‖)
    (f := fun i => p i * (r i - m)^2) (g := fun i => p i * ‖v i - z‖^2)
    (fun i _ => mul_nonneg (hp i) (sq_nonneg _)) (fun i _ => mul_nonneg (hp i) (sq_nonneg _))
    (fun i _ => by rw [norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]; exact le_of_eq (by ring))
  apply le_trans (mul_le_mul_of_nonneg_left
    ((pow_le_pow_left₀ (norm_nonneg _) hnorm 2).trans h) (by nlinarith : 0 ≤ 1-δ^2))
  rw [← mul_assoc]
  exact mul_le_mul_of_nonneg_right (variance_ratio p r hp hs m δ hm hd hn hb)
    (sum_nonneg fun i _ => mul_nonneg (hp i) (sq_nonneg _))

#print axioms vector_gate

theorem tilt_error {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (p r : I → ℝ) (v : I → V) (hp : ∀ i, 0 ≤ p i) (hs : ∑ i, p i = 1)
    (m δ : ℝ) (hm : ∑ i, p i * r i = m) (mp : 0 < m) (hd : δ < 1) (hn : 0 ≤ δ)
    (hb : ∀ i, |r i - 1| ≤ δ) (z y : V)
    (hz : ∑ i, p i • v i = z) (hy : ∑ i, (p i * r i) • v i = m • y) :
    (1-δ^2)*‖y-z‖^2 ≤ δ^2 * ∑ i, p i * ‖v i - z‖^2 := by
  have eq : ∑ i, (p i * (r i - m)) • (v i - z) = m • (y-z) := by
    simp only [smul_sub, sum_sub_distrib, mul_sub, sub_smul]
    rw [hy, ← sum_smul, ← sum_smul, hm, ← sum_mul, hs, one_mul, sub_self, sub_zero]
    simp_rw [mul_comm _ m, mul_smul, ← smul_sum, hz]
  have h := vector_gate p r v z hp hs m δ hm hd hn hb
  rw [eq, norm_smul, Real.norm_of_nonneg mp.le, mul_pow] at h
  apply le_of_mul_le_mul_left _ (pow_pos mp 2)
  linarith only [h]

#print axioms tilt_error
end Tilt
