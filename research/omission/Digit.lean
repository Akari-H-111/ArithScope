import Mixed
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Ring

namespace Digit
open Finset
variable {R : Type} [CommRing R] {X : Type} [Fintype X] [DecidableEq X] [Zero X]

def enc (a x : X) : R :=
  if a = 0 then 1 else (if a = x then 1 else 0) - (if 0 = x then 1 else 0)

def dec (x b : X) : R :=
  if b = 0 then 1 else (if b = x then (Fintype.card X : R) else 0) - 1

theorem left (a b : X) :
    ∑ x, (enc a x : R) * dec x b = if a = b then (Fintype.card X : R) else 0 := by
  by_cases ha : a = 0
  · subst a
    by_cases hb : b = 0
    · simp [enc, dec, hb]
    · simp [enc, dec, hb, Ne.symm hb, sum_sub_distrib]
  · simp only [enc, if_neg ha, sub_mul, ite_mul, one_mul, zero_mul,
      sum_sub_distrib, sum_ite_eq, mem_univ, if_true]
    by_cases hb : b = 0
    · simp [dec, hb, ha]
    · simp [dec, hb, eq_comm (a := b) (b := a)]

theorem right (x y : X) :
    ∑ a, (dec x a : R) * enc a y = if x = y then (Fintype.card X : R) else 0 := by
  let n := (Fintype.card X : R)
  have e (a : X) : (dec x a : R) * enc a y =
      (if a = 0 then 1 else 0) + ((if a = x then n else 0)-1) *
        ((if a = y then 1 else 0)-(if (0:X) = y then 1 else 0)) := by
    by_cases ha : a = 0 <;> simp [ha, enc, dec, n]
  simp_rw [e]
  rw [sum_add_distrib]
  simp only [mul_sub, sum_sub_distrib, mul_ite, mul_one, mul_zero]
  by_cases hy : (0:X) = y
  · subst y
    simp [sum_sub_distrib, n, eq_comm]
  · simp [hy, n, eq_comm]

variable {I : Type} [Fintype I] [DecidableEq I] {Y : I → Type}
  [∀ i, Fintype (Y i)] [∀ i, DecidableEq (Y i)] [∀ i, Zero (Y i)]
abbrev Site (Y : I → Type) := ∀ i, Y i
def Q (a x : Site Y) : R := ∏ i, enc (a i) (x i)
def P (x a : Site Y) : R := ∏ i, dec (x i) (a i)

omit [∀ i, Zero (Y i)] in
theorem diag (a b : Site Y) :
    (∏ i, if a i = b i then (Fintype.card (Y i) : R) else 0) =
    if a = b then (Fintype.card (Site Y) : R) else 0 := by
  by_cases h : a = b
  · subst b; simp [Fintype.card_pi]
  · obtain ⟨i,hi⟩ := Function.ne_iff.mp h
    rw [if_neg h]
    exact prod_eq_zero (mem_univ i) (if_neg hi)

theorem qp (a b : Site Y) :
    ∑ x, (Q a x : R) * P x b = if a = b then (Fintype.card (Site Y) : R) else 0 := by
  unfold Q P
  simp_rw [← prod_mul_distrib]
  rw [← Fintype.prod_sum (fun i x => (enc (a i) x : R) * dec x (b i))]
  simp_rw [left]
  exact diag a b

theorem pq (x y : Site Y) :
    ∑ a, (P x a : R) * Q a y = if x = y then (Fintype.card (Site Y) : R) else 0 := by
  unfold P Q
  simp_rw [← prod_mul_distrib]
  rw [← Fintype.prod_sum (fun i a => (dec (x i) a : R) * enc a (y i))]
  simp_rw [right]
  exact diag x y

inductive Mode | off | top | full

def takeDigit (kind : Mode) (a : X) : R :=
  match kind with
  | .off => if a = 0 then 1 else 0
  | .top => if a = 0 then 0 else 1
  | .full => 1

def kernel (kind : Mode) (x y : X) : R :=
  match kind with
  | .off => 1
  | .top => (if x = y then (Fintype.card X : R) else 0) - 1
  | .full => if x = y then (Fintype.card X : R) else 0

theorem digit_kernel (kind : Mode) (x y : X) :
    ∑ a, (takeDigit kind a : R) * (dec x a * enc a y) = kernel kind x y := by
  cases kind with
  | off => simp only [takeDigit, ite_mul, one_mul, zero_mul, sum_ite_eq', mem_univ, if_true]; simp [dec, enc, kernel]
  | full => simp only [takeDigit, one_mul, right, kernel]
  | top =>
    have eq (a : X) : (takeDigit .top a : R) = 1 - takeDigit .off a := by
      by_cases h : a = 0 <;> simp [takeDigit,h]
    simp_rw [eq, sub_mul, one_mul, sum_sub_distrib, right]
    simp only [takeDigit, ite_mul, one_mul, zero_mul, sum_ite_eq', mem_univ, if_true]
    simp [dec, enc, kernel]

theorem band (k : I → Mode) (x y : Site Y) :
    ∑ a, (∏ i, (takeDigit (k i) (a i) : R)) * (P x a * Q a y) =
      ∏ i, kernel (k i) (x i) (y i) := by
  unfold P Q
  simp_rw [← prod_mul_distrib]
  rw [← Fintype.prod_sum (fun i a => (takeDigit (k i) a : R) * (dec (x i) a * enc a (y i)))]
  simp_rw [digit_kernel]

variable {B C : Type}

def mix (m : Site Y → Site Y → R) (x : Site Y → B → R) (i : Site Y) (b : B) :=
  ∑ j, m i j * x j b

theorem inverse (x : Site Y → B → R) (i : Site Y) (b : B) :
    mix Q (mix P x) i b = (Fintype.card (Site Y) : R) * x i b := by
  unfold mix
  simp_rw [mul_sum, ← mul_assoc]
  rw [sum_comm]
  simp_rw [← sum_mul, qp]
  simp [ite_mul]

theorem mixed_card (f : Site Y → (B → R) → (C → R)) (a : R)
    (ha : (Fintype.card (Site Y) : R) * a = 1)
    [Fintype (Set.range (fun x => mix P (Mixed.block f (mix Q x))))]
    [∀ i, Fintype (Set.range (f i))] :
    Fintype.card (Set.range (fun x => mix P (Mixed.block f (mix Q x)))) =
      ∏ i, Fintype.card (Set.range (f i)) := by
  apply Mixed.image_product f _ (mix Q) (mix P) (fun _ => rfl)
    (fun x => mix P (fun i b => a * x i b)) (mix Q)
  · intro z
    refine ⟨z, ?_⟩
    funext i b
    simp only [Function.comp_apply, inverse, ← mul_assoc, ha, one_mul]
  · intro x y h
    funext i b
    have eq := congrFun (congrFun h i) b
    simp only [Function.comp_apply, inverse] at eq
    have e := congrArg (a * ·) eq
    simpa only [← mul_assoc, mul_comm a (Fintype.card (Site Y) : R), ha, one_mul] using e

#print axioms band
#print axioms mixed_card
end Digit
