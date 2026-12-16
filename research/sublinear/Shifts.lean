import ProfileLaw

namespace Canonical
open Cyclic PrimeStep Unified Finset
noncomputable section
variable (m n : ℕ)

def total (x : V (Sites m n)) (a t : ℕ) : ℤ :=
  let _ := enumeration m n
  ∑ j, if idx m n j % (m+2)^a = t % (m+2)^a then x j else 0

def shift (x : V (Sites m n)) : ℕ → ℕ → ℤ
  | 0 => fun t => total m n x 0 t
  | a+1 => fun t => radix m ^ (a+1) * total m n x (a+1) t - radix m ^ a * total m n x a t

theorem down (x : V (Sites m (n+1))) (a t : ℕ) (ha : a ≤ n) :
    total m (n+1) x a t = total m n (mass (n := n) x) a t := by
  let _ := enumeration m n
  have h (i : Sites m n) (c : D (Fin m)) :
      idx m (n+1) (i,c) % (m+2)^a = idx m n i % (m+2)^a := by
    rw [← idx_mod n i c,Nat.mod_mod_of_dvd _ (pow_dvd_pow _ ha)]
  unfold total
  change (∑ j : Sites m n × D (Fin m), if idx m (n+1) j % (m+2)^a = t % (m+2)^a then x j else 0) = _
  rw [Fintype.sum_prod_type]
  apply sum_congr rfl
  intro i _
  simp_rw [h]
  unfold mass
  split <;> simp_all

theorem push (x : V (Sites m (n+1))) (a t : ℕ) (ha : a ≤ n) :
    shift m (n+1) x a t = shift m n (mass (n := n) x) a t := by
  cases a with
  | zero => exact down _ _ _ _ _ ha
  | succ a => simp only [shift,down m n x _ _ ha,down m n x a t (by omega)]

theorem single (x : V (Sites m n)) (j : Sites m n) :
    total m n x n (idx m n j) = x j := by
  let _ := enumeration m n
  have h (i : Sites m n) : idx m n i % (m+2)^n = idx m n i := Nat.mod_eq_of_lt (idx_lt n i)
  unfold total
  classical
  simp only [h,(idx_injective n).eq_iff]
  simp

theorem top (x : V (Sites m (n+1))) (i : Sites m n) (c : D (Fin m))
    (t : ℕ) (ht : t % (m+2)^(n+1) = idx m (n+1) (i,c)) :
    shift m (n+1) x (n+1) t = radix m ^ n * contrast (n := n) x i c := by
  have h (a : ℕ) (ha : a ≤ n+1) :
      total m (n+1) x a t = total m (n+1) x a (idx m (n+1) (i,c)) := by
    unfold total
    simp only [← ht,Nat.mod_mod_of_dvd _ (pow_dvd_pow (m+2) ha)]
  simp only [shift]
  rw [h _ le_rfl,h n (by omega),single m (n+1) x (i,c),down m n x n (idx m (n+1) (i,c)) le_rfl]
  have hm : total m n (mass (n := n) x) n (idx m (n+1) (i,c)) =
      total m n (mass (n := n) x) n (idx m n i) := by
    unfold total
    simp only [idx_mod,Nat.mod_eq_of_lt (idx_lt n i)]
  rw [hm,single m n (mass (n := n) x) i,pow_succ]
  simp only [contrast]
  ring

theorem shifts (on : ℕ → Bool) (q : ℕ) (x y : V (Sites m n)) :
    full m on q n x y ↔
      ∀ a ≤ n, on a = true → ∀ t : ℕ,
        (shift m n x a t : ZMod q) = (shift m n y a t : ZMod q) := by
  induction n with
  | zero =>
    have h (w : V (Sites m 0)) (t : ℕ) : shift m 0 w 0 t = w () := by
      change (∑ j : Unit, if idx m 0 j % (m+2)^0 = t % (m+2)^0 then w j else 0) = _
      simp [Nat.mod_one]
      exact sum_singleton (f := fun i : Unit => w i) ()
    simp [full,h]
  | succ n ih =>
    simp only [full,ih]
    constructor
    · rintro ⟨lo,hi⟩ a ha hon t
      by_cases h : a ≤ n
      · rw [push _ _ _ _ _ h,push _ _ _ _ _ h]
        exact lo a h hon t
      have he : a = n+1 := by omega
      subst a
      obtain ⟨j,hj⟩ := (coord m (n+1)).surjective ⟨t % (m+2)^(n+1),Nat.mod_lt _ (pow_pos (by omega) _)⟩
      change Sites m n × D (Fin m) at j
      rcases j with ⟨i,c⟩
      have e : t % (m+2)^(n+1) = idx m (n+1) (i,c) := congrArg Fin.val hj.symm
      rw [top _ _ _ i c t e,top _ _ _ i c t e]
      exact hi hon i c
    · intro h
      constructor
      · intro a ha hon t
        simpa only [push _ _ _ _ _ ha] using h a (by omega) hon t
      · intro hon i c
        have hm := Nat.mod_eq_of_lt (idx_lt (n+1) (m := m) (i,c))
        simpa only [top _ _ _ i c _ hm] using h (n+1) le_rfl hon (idx m (n+1) (i,c))

#print axioms shifts
end
end Canonical
