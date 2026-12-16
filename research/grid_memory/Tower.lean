import PrimeStep
namespace PrimeStep
open Finset

variable {I J : Type} [Fintype J]

def split : V (I × D J) ≃+ V (I × D J) where
  toFun x a := match a.2 with
    | none => ∑ j, x (a.1,j)
    | some j => x (a.1,some j)
  invFun x a := match a.2 with
    | none => x (a.1,none) - ∑ j, x (a.1,some j)
    | some j => x (a.1,some j)
  left_inv x := by funext ⟨i,j⟩; cases j <;> simp [Fintype.sum_option]
  right_inv x := by funext ⟨i,j⟩; cases j <;> simp [Fintype.sum_option]
  map_add' x y := by funext ⟨i,j⟩; cases j <;> simp [sum_add_distrib]

def step (p P : ℤ) (T : V I → V I) (x : V (I × D J)) := extend p P T (split x)

theorem child (p P : ℤ) (T : V I → V I) (x : V (I × D J)) (i : I) (j : Option J) :
    step p P T x (i,some j) = P * p * x (i,some j) - P * ∑ k, x (i,k) := by
  simp [step, extend, split]
  ring

def Sites (m : ℕ) : ℕ → Type
  | 0 => Unit
  | n+1 => Sites m n × D (Fin m)

def radix (m : ℕ) : ℤ := m + 2

def level (m : ℕ) (on : ℕ → Bool) (n : ℕ) : ℤ :=
  if on (n+1) then radix m ^ n else 0

def transform (m : ℕ) (on : ℕ → Bool) : (n : ℕ) → V (Sites m n) → V (Sites m n)
  | 0 => fun x i => (if on 0 then 1 else 0) * x i
  | n+1 => step (J := Fin m) (I := Sites m n) (radix m) (level m on n) (transform m on n)

def weights (m : ℕ) (on : ℕ → Bool) : (n : ℕ) → V (Sites m n)
  | 0 => fun _ => if on 0 then 1 else 0
  | n+1 => fun a => pivots (J := Fin m) (radix m) (level m on n) (weights m on n a.1) a.2

theorem invariant (m : ℕ) (on : ℕ → Bool) (n : ℕ) (i : Sites m n) :
    weights m on n i = 0 ∨ weights m on n i ∣ radix m ^ n := by
  induction n with
  | zero => cases hb : on 0 <;> simp [weights, hb]
  | succ n ih =>
    change Sites m n × D (Fin m) at i
    rcases i with ⟨i,_|(_|j)⟩
    · change weights m on n i = 0 ∨ weights m on n i ∣ _
      rw [pow_succ]
      exact (ih i).imp_right fun h => dvd_mul_of_dvd_left h _
    · simp only [weights, pivots, level, pow_succ]
      split_ifs <;> simp
    · simp only [weights, pivots, level, pow_succ]
      split_ifs <;> simp

theorem tower_diagonal (m : ℕ) (on : ℕ → Bool) (n : ℕ) :
    Diagonal (transform m on n) (weights m on n) := by
  induction n with
  | zero => exact ⟨AddEquiv.refl _, AddEquiv.refl _, fun _ _ => rfl⟩
  | succ n ih =>
    have h (i : Sites m n) : weights m on n i = 0 ∨ weights m on n i ∣ level m on n := by
      unfold level
      split
      · exact invariant m on n i
      · exact Or.inr (dvd_zero _)
    obtain ⟨U,W,eq⟩ := refineLevel (J := Fin m) (radix m) (level m on n) _ _ ih h
    exact ⟨split.trans U, W, fun x i => eq (split x) i⟩

#print axioms tower_diagonal

theorem profile {A : Type} [Fintype A] (p P : ℤ) (d : A → ℤ)
    (m : ℕ) (g : ℤ → ℕ) :
    (∑ a : A × D (Fin m), g (pivots p P (d a.1) a.2)) =
    (∑ i, g (d i)) + (∑ i, if d i = 0 then g P else g (P*p)) +
      Fintype.card A * (m * g (P*p)) := by
  rw [Fintype.sum_prod_type]
  simp only [Fintype.sum_option, pivots, sum_const, card_univ, Fintype.card_fin, smul_eq_mul]
  simp_rw [apply_ite g]
  rw [sum_add_distrib, sum_add_distrib, sum_const, card_univ, smul_eq_mul, add_assoc]

#print axioms profile
end PrimeStep
