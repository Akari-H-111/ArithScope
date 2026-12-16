import Digit
import Mathlib.Data.ZMod.Basic
namespace Digit
open Finset
variable {I : Type} [Fintype I] [DecidableEq I] {Y : I → Type}
  [∀ i, Fintype (Y i)] [∀ i, DecidableEq (Y i)] [∀ i, Zero (Y i)]
variable {R : Type} [CommRing R] {B C : Type} [Fintype B]

def component (mode : C → I → Mode) (g : C → B → R) (a : Site Y) (v : B → R) (c : C) :=
  (∏ i, takeDigit (mode c i) (a i)) * ∑ b, g c b * v b

def stack (mode : C → I → Mode) (g : C → B → R) (v : Site Y → B → R) (x : Site Y) (c : C) :=
  ∑ y : Site Y, (∏ i, kernel (mode c i) (x i) (y i)) * ∑ b, g c b * v y b

theorem factor (mode : C → I → Mode) (g : C → B → R) (v : Site Y → B → R) :
    stack mode g v = mix P (Mixed.block (component mode g) (mix Q v)) := by
  funext x c
  unfold stack
  simp_rw [← band, sum_mul]
  rw [sum_comm]
  unfold Mixed.block component mix
  apply sum_congr rfl
  intro a _
  simp_rw [mul_sum]
  rw [sum_comm]
  apply sum_congr rfl
  intro b _
  apply sum_congr rfl
  intro y _
  ring

theorem stack_size (mode : C → I → Mode) (g : C → B → R) (a : R)
    (ha : (Fintype.card (Site Y) : R) * a = 1)
    [Fintype (Set.range (stack (Y := Y) mode g))]
    [∀ j : Site Y, Fintype (Set.range (component mode g j))] :
    Fintype.card (Set.range (stack (Y := Y) mode g)) =
      ∏ j : Site Y, Fintype.card (Set.range (component mode g j)) := by
  classical
  apply Mixed.image_product (component mode g) _ (mix Q) (mix P) (factor mode g)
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


theorem modular_stack (n : ℕ) (mode : C → I → Mode) (g : C → B → ZMod n)
    (cop : (Fintype.card (Site Y)).Coprime n)
    [Fintype (Set.range (stack (Y := Y) mode g))]
    [∀ j : Site Y, Fintype (Set.range (component mode g j))] :
    Fintype.card (Set.range (stack (Y := Y) mode g)) =
      ∏ j : Site Y, Fintype.card (Set.range (component mode g j)) := by
  obtain ⟨u, hu⟩ := (ZMod.isUnit_iff_coprime _ _).mpr cop
  apply stack_size mode g (↑u⁻¹)
  rw [← hu]
  exact u.mul_inv

#print axioms factor
#print axioms modular_stack
end Digit
