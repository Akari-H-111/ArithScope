import Mathlib.Algebra.BigOperators.Pi
import Projection
import TowerImage

open PrimeStep Finset Digit
namespace Unified
noncomputable section

def stage (m : ℕ) : (n : ℕ) → Sites m n → ℕ
  | 0 => fun _ => 0
  | n+1 => fun i => match i.2 with
    | none => stage m n i.1
    | some _ => n+1

theorem select (m n : ℕ) (on : ℕ → Bool) (x : V (Sites m n)) (i : Sites m n) :
    transform m on n x i =
      if on (stage m n i) then transform m (fun _ => true) n x i else 0 := by
  induction n with
  | zero => cases h : on 0 <;> simp [stage, transform, h]
  | succ n ih =>
    change Sites m n × D (Fin m) at i
    rcases i with ⟨i,_|j⟩
    · exact ih (fun y => ∑ j, x (y,j)) i
    · cases h : on (n+1) <;> simp [stage, transform, step, extend, level, h]

variable {B : Type} [Fintype B]
open scoped Classical in
def entries (T : V B → V B) (i j : B) := T (fun b => if b = j then 1 else 0) i

theorem linearize (T : V B → V B) (d : V B) (h : Diagonal T d) (x : V B) (i : B) :
    T x i = ∑ j, entries T i j * x j := by
  classical
  obtain ⟨U,W,h⟩ := h
  let e := fun j b : B => if b = j then (1:ℤ) else 0
  have splitX : ∑ j, x j • e j = x := by
    funext b
    rw [sum_apply]; simp [Pi.smul_apply, e, mul_ite]
  have splitT : T x = ∑ j, x j • T (e j) := by
    apply W.injective
    rw [map_sum]
    funext b
    rw [h, sum_apply]
    have u : U x b = ∑ j, x j * U (e j) b := by
      conv_lhs => rw [← splitX]
      rw [map_sum, sum_apply]
      apply sum_congr rfl
      intro j _
      rw [map_zsmul, Pi.smul_apply, zsmul_eq_mul, Int.cast_id]
    rw [u,mul_sum]
    apply sum_congr rfl
    intro j _
    rw [map_zsmul, Pi.smul_apply, zsmul_eq_mul, Int.cast_id, h]
    ring
  rw [splitT, sum_apply]
  apply sum_congr rfl
  intro j _
  rw [Pi.smul_apply,zsmul_eq_mul,mul_comm]
  rfl

def matrix (T : V B → V B) (q : ℕ) (v : B → ZMod q) (i : B) :=
  ∑ j, (entries T i j : ZMod q) * v j

theorem matrix_image (T : V B → V B) (d : V B) (h : Diagonal T d) (q : ℕ) :
    Set.range (matrix T q) = Set.range (Profile.reduce q ∘ T) := by
  have eq : matrix T q ∘ Profile.reduce q = Profile.reduce q ∘ T := by
    funext x i
    change matrix T q _ _ = ((T x i : ℤ) : ZMod q)
    rw [linearize T d h]
    simp only [matrix,Profile.reduce,Int.cast_sum,Int.cast_mul]
  have onto : Function.Surjective (Profile.reduce (I := B) q) :=
    fun v => ⟨(fun i => (v i).cast), funext fun i => ZMod.intCast_zmod_cast _⟩
  rw [← eq, onto.range_comp]

theorem same_range_size {A E F : Type} (f : A → E) (g : A → F)
    (h : ∀ x y, f x = f y ↔ g x = g y) :
    Nat.card (Set.range f) = Nat.card (Set.range g) := by
  classical
  let lift : Set.range f → A := fun a => a.property.choose
  have back (x : Set.range f) : f (lift x) = x.val := x.property.choose_spec
  let u : Set.range f → Set.range g := fun x => ⟨g (lift x),lift x,rfl⟩
  apply Nat.card_congr (Equiv.ofBijective u ?_)
  constructor
  · intro x y e
    have eq := (h (lift x) (lift y)).mpr (congrArg Subtype.val e)
    rw [back,back] at eq
    exact Subtype.ext eq
  · rintro ⟨_,x,rfl⟩
    refine ⟨⟨_,x,rfl⟩,Subtype.ext ?_⟩
    exact (h _ x).mp (back ⟨_,x,rfl⟩)

end
end Unified
