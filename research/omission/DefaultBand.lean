import Coverage
import Projection
import BankData
open Finset Grid.CRTCode
namespace Digit
set_option maxHeartbeats 4000000
set_option maxRecDepth 10000

def axis (m : ℕ) (j : Fin 10) : Mode :=
  if place j * radix j ∣ m then
    if place j * radix j * radix j ∣ m then .full else .top
  else .off

def elem (m x y : ℕ) (j : Fin 10) : ℤ :=
  let p := radix j
  let a := if x / place j % p = y / place j % p then (p : ℤ) else 0
  match axis m j with
  | .off => 1
  | .top => a-1
  | .full => a

def ramanujan120 (m x y : ℕ) : ℤ :=
  (m.totient : ℤ) * ArithScope.Fixed.primitive.getD (m / Nat.gcd m (x+m-y) - 1) 0

theorem finite_table : ∀ m ∈ Icc 1 16, ∀ x < m, ∀ y < m,
    (120 : ℤ) * (∏ j, elem m x y j) = ramanujan120 m x y := by
  decide +kernel

theorem atom (m x y : ℕ) (j : Fin 10) :
    (kernel (axis m j) (expand radix place x j) (expand radix place y j) : ℤ) =
    elem m (x%m) (y%m) j := by
  by_cases h : place j * radix j ∣ m
  · have hj : j ∈ digits radix place m := mem_filter.mpr ⟨mem_univ _, h⟩
    rw [expand_mod _ _ _ m j hj, expand_mod radix place y m j hj]
    unfold elem kernel expand Z
    simp only [ZMod.card, ZMod.natCast_eq_natCast_iff, Nat.ModEq]
    cases axis m j <;> rfl
  · simp [kernel, elem, axis, h]

theorem full_order (m : ℕ) (hm : m ∈ Icc 1 16) (x y : ℕ) :
    (120:ℤ) * (∑ a : Site (Z radix), (∏ j, takeDigit (axis m j) (a j)) *
      (P (expand radix place x) a * Q a (expand radix place y))) =
      ramanujan120 m (x%m) (y%m) := by
  rw [band]
  simp_rw [atom]
  exact finite_table m hm _ (Nat.mod_lt _ (default_pos m hm)) _ (Nat.mod_lt _ (default_pos m hm))

#print axioms full_order
end Digit
