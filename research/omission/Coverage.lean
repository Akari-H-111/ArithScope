import CRTCode
import Mathlib.Data.Nat.ModEq
namespace Grid.CRTCode
open Finset

variable {D : Type} [Fintype D] (P Q : D → ℕ)

theorem separates_of_cover (base : ∀ j, 1 < P j)
    (placePos : ∀ j, 0 < Q j)
    (chain : ∀ j, Q j = 1 ∨ ∃ k, Q k * P k = Q j)
    (m : ℕ) (cover : m ∣ (digits P Q m).lcm fun j => Q j * P j) :
    Separates P Q m := by
  intro a ha b hb he
  have same (j : D) (hj : j ∈ digits P Q m) : a ≡ b [MOD Q j * P j] := by
    generalize eq : Q j = n
    induction n using Nat.strong_induction_on generalizing j with
    | h n ih =>
      have pref : a % n = b % n := by
        rcases chain j with h | ⟨k,h⟩
        · rw [← eq,h,Nat.mod_one,Nat.mod_one]
        have hk : k ∈ digits P Q m :=
          mem_filter.mpr ⟨mem_univ _, h.symm ▸ (show Q j ∣ m from
            dvd_trans (dvd_mul_right _ _) (mem_filter.mp hj).2)⟩
        have lt : Q k < n := by
          rw [← eq, ← h]
          exact lt_mul_of_one_lt_right (placePos k) (base k)
        rw [← eq, ← h]
        exact ih _ lt k hk rfl
      have digit := he j hj
      rw [eq] at digit
      show a % (n * P j) = b % (n * P j)
      have decomp (t : ℕ) : t % (n * P j) = n * (t / n % P j) + t % n := by
        have hh := Nat.div_add_mod (t % (n * P j)) n
        rw [Nat.mod_mul_right_div_self, Nat.mod_mul_right_mod] at hh
        exact hh.symm
      rw [decomp, decomp, digit, pref]
  have ab : m ∣ b-a := dvd_trans cover (Finset.lcm_dvd_iff.mpr fun j hj => (same j hj).dvd')
  have ba : m ∣ a-b := dvd_trans cover (Finset.lcm_dvd_iff.mpr fun j hj => (same j hj).symm.dvd')
  by_contra h
  rcases lt_or_gt_of_ne h with h | h
  · have := Nat.le_of_dvd (Nat.sub_pos_of_lt h) ab; omega
  · have := Nat.le_of_dvd (Nat.sub_pos_of_lt h) ba; omega

theorem default_separates_full : Separates radix place 720720 := by
  apply separates_of_cover
  · decide +kernel
  · decide +kernel
  · decide +kernel
  · decide +kernel

theorem full_bijection : Function.Bijective (toDigits radix place 720720) :=
  toDigits_bijective radix place _ default_separates_full (by decide +kernel)

#print axioms full_bijection
end Grid.CRTCode
