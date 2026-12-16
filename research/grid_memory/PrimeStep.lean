import Mathlib.Algebra.Module.Equiv.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Ring

namespace PrimeStep
open Finset
abbrev V (I : Type) := I → ℤ
abbrev D (J : Type) := Option (Option J)
variable {I J : Type}

def block (p P d : ℤ) (x : V (D J)) : V (D J)
  | none => d * x none
  | some j => P * (p * x (some j) - x none)

def pivots (p P d : ℤ) : D J → ℤ
  | none => d
  | some none => if d = 0 then P else P*p
  | some (some _) => P*p

def occupied (k : ℤ) : V (D J) ≃+ V (D J) where
  toFun x
    | none => x none
    | some j => x (some j) + k * x none
  invFun x
    | none => x none
    | some j => x (some j) - k * x none
  left_inv x := by funext j; cases j <;> simp
  right_inv x := by funext j; cases j <;> simp
  map_add' x y := by funext j; cases j <;> simp; ring

def freeIn (p : ℤ) : V (D J) ≃+ V (D J) where
  toFun x
    | none => x (some none)
    | some none => p * x (some none) - x none
    | some (some j) => x (some (some j)) - x (some none)
  invFun x
    | none => p * x none - x (some none)
    | some none => x none
    | some (some j) => x (some (some j)) + x none
  left_inv x := by funext j; rcases j with _|(_|j) <;> simp
  right_inv x := by funext j; rcases j with _|(_|j) <;> simp
  map_add' x y := by funext j; rcases j with _|(_|j) <;> simp <;> ring

def freeOut : V (D J) ≃+ V (D J) where
  toFun x
    | none => x none
    | some none => x (some none)
    | some (some j) => x (some (some j)) - x (some none)
  invFun x
    | none => x none
    | some none => x (some none)
    | some (some j) => x (some (some j)) + x (some none)
  left_inv x := by funext j; rcases j with _|(_|j) <;> simp
  right_inv x := by funext j; rcases j with _|(_|j) <;> simp
  map_add' x y := by funext j; rcases j with _|(_|j) <;> simp; ring

def Diagonal (T : V I → V I) (d : I → ℤ) : Prop :=
  ∃ U W : V I ≃+ V I, ∀ x i, W (T x) i = d i * U x i

theorem single (p P d : ℤ) (hd : d = 0 ∨ d ∣ P) :
    Diagonal (I := D J) (block p P d) (pivots p P d) := by
  by_cases hz : d = 0
  · subst d
    refine ⟨freeIn p, freeOut, ?_⟩
    intro x j
    rcases j with _|(_|j) <;> simp [freeIn, freeOut, block, pivots]; ring
  obtain ⟨k,hk⟩ := hd.resolve_left hz
  refine ⟨AddEquiv.refl _, occupied k, ?_⟩
  intro x j
  rcases j with _|(_|j) <;> simp [occupied, block, pivots, hz,hk] <;> ring

open scoped Classical
def columns (U W : V I ≃+ V I) : V (I × D J) ≃+ V (I × D J) where
  toFun x a := (if a.2 = none then U else W) (fun i => x (i,a.2)) a.1
  invFun x a := (if a.2 = none then U else W).symm (fun i => x (i,a.2)) a.1
  left_inv x := by funext ⟨i,j⟩; cases j <;> simp
  right_inv x := by funext ⟨i,j⟩; cases j <;> simp
  map_add' x y := by
    funext a
    exact congrFun (map_add (if a.2 = none then U else W)
      (fun i => x (i,a.2)) (fun i => y (i,a.2))) a.1

def rows (U : I → V (D J) ≃+ V (D J)) : V (I × D J) ≃+ V (I × D J) where
  toFun x a := U a.1 (fun j => x (a.1,j)) a.2
  invFun x a := (U a.1).symm (fun j => x (a.1,j)) a.2
  left_inv x := by funext a; simp
  right_inv x := by funext a; simp
  map_add' x y := by
    funext a
    exact congrFun (map_add (U a.1) (fun j => x (a.1,j)) (fun j => y (a.1,j))) a.2

def extend (p P : ℤ) (T : V I → V I) (x : V (I × D J)) (a : I × D J) : ℤ :=
  match a.2 with
  | none => T (fun i => x (i,none)) a.1
  | some j => P * (p * x (a.1,some j) - x (a.1,none))

theorem refineLevel (p P : ℤ) (T : V I → V I) (d : I → ℤ)
    (prev : Diagonal T d) (hd : ∀ i, d i = 0 ∨ d i ∣ P) :
    Diagonal (extend (J := J) p P T) (fun a => pivots p P (d a.1) a.2) := by
  obtain ⟨U,W,h⟩ := prev
  choose L R he using fun i => single (J := J) p P (d i) (hd i)
  refine ⟨(columns U U).trans (rows L), (columns W U).trans (rows R), ?_⟩
  intro x a
  have eq : (fun j => columns W U (extend p P T x) (a.1,j)) =
      block p P (d a.1) (fun j => columns U U x (a.1,j)) := by
    funext j
    cases j with
    | none => simp [columns, extend, block, h]
    | some j =>
      have hh (u v : V I) : U (P • (p • u - v)) = P • (p • U u - U v) := by
        rw [map_zsmul, map_sub, map_zsmul]
      have h' := congrFun (hh (fun i => x (i,some j)) (fun i => x (i,none))) a.1
      simpa [columns, extend, block, Pi.sub_def, Pi.smul_def] using h'
  change R a.1 (fun j => columns W U (extend p P T x) (a.1,j)) a.2 = _
  rw [eq]
  exact he a.1 _ a.2

end PrimeStep
