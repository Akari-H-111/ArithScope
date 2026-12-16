import Mathlib.Analysis.Complex.Exponential
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FieldSimp

namespace ArithScope.Fixed
def scale : ℕ := 1920 * 2^170

def down (a k : ℕ) : ℕ :=
  match k with
  | 0 => a
  | j+1 => (down a j)^2 / scale

def up (a k : ℕ) : ℕ :=
  match k with
  | 0 => a
  | j+1 => (up a j)^2 / scale + 1

def lo (n : ℕ) := down (scale - n * 2^86) 84
def hi (n : ℕ) := up (scale^2 / (scale + n * 2^86) + 1) 84

theorem spos : 0 < (scale : ℝ) := by unfold scale; norm_num

private theorem rounding (a d : ℕ) (hd : 0 < d) :
    ((a / d : ℕ) : ℝ) * d ≤ a ∧ (a : ℝ) ≤ ((a / d : ℕ) + 1 : ℝ) * d := by
  constructor
  · exact_mod_cast Nat.div_mul_le_self a d
  · exact_mod_cast (Nat.lt_mul_div_succ a hd).le.trans_eq (Nat.mul_comm _ _)

private theorem iterate (a b : ℕ) (x : ℝ)
    (ha : (a : ℝ) ≤ scale * Real.exp x) (hb : (scale : ℝ) * Real.exp x ≤ b) (k : ℕ) :
    (down a k : ℝ) ≤ scale * Real.exp (2^k * x) ∧
    (scale : ℝ) * Real.exp (2^k * x) ≤ up b k := by
  induction k with
  | zero => simpa [down, up] using And.intro ha hb
  | succ k ih =>
    have h := spos
    have hs : 0 < scale := by exact_mod_cast h
    rw [show (2:ℝ)^(k+1)*x = 2^k*x + 2^k*x by ring, Real.exp_add, down, up]
    have l := (rounding ((down a k)^2) scale hs).1
    have u := (rounding ((up b k)^2) scale hs).2
    rw [Nat.cast_pow] at l u
    rw [Nat.cast_add, Nat.cast_one]
    constructor
    · apply le_of_mul_le_mul_right _ h
      exact l.trans ((pow_le_pow_left₀ (Nat.cast_nonneg _) ih.1 2).trans_eq (by ring))
    · apply le_of_mul_le_mul_right _ h
      exact le_trans (le_of_eq (by ring : _ = ((scale:ℝ) * Real.exp (2^k*x))^2))
        ((pow_le_pow_left₀ (mul_nonneg h.le (Real.exp_pos _).le) ih.2 2).trans u)

theorem enclose (n : ℕ) :
    (lo n : ℝ) ≤ scale * Real.exp (-(n : ℝ)/1920) ∧
    (scale : ℝ) * Real.exp (-(n : ℝ)/1920) ≤ hi n := by
  let t := n * 2^86
  let y : ℝ := (t : ℝ) / scale
  have hs := spos
  have eq : (2:ℝ)^84 * (-y) = -(n : ℝ)/1920 := by
    unfold y t scale
    push_cast
    ring
  rw [← eq]
  apply iterate (scale-t) (scale^2 / (scale+t)+1) (-y)
  · by_cases ht : t ≤ scale
    · rw [Nat.cast_sub ht]
      refine le_trans ?_ (mul_le_mul_of_nonneg_left (Real.add_one_le_exp (-y)) hs.le)
      unfold y
      field_simp
      linarith
    · rw [Nat.sub_eq_zero_of_le (le_of_not_ge ht), Nat.cast_zero]
      exact mul_nonneg hs.le (Real.exp_pos _).le
  · rw [Real.exp_neg, ← div_eq_mul_inv, Nat.cast_add, Nat.cast_one]
    apply (div_le_iff₀ (Real.exp_pos _)).mpr
    refine le_trans ?_ (mul_le_mul_of_nonneg_left (Real.add_one_le_exp y) (by positivity))
    have hr := (rounding (scale^2) (scale+t) (Nat.add_pos_left (by exact_mod_cast hs) _)).2
    rw [Nat.cast_pow, Nat.cast_add] at hr
    unfold y
    field_simp
    nlinarith only [hr]

#print axioms enclose
end ArithScope.Fixed
