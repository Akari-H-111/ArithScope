import ArithmeticSmith
import Mathlib.Data.Nat.Factorization.Basic

namespace Canonical
open Grid.CRTCode Finset Unified
noncomputable section
variable (N : ℕ) [NeZero N]

abbrev Axis (n : ℕ) := Σ r : n.primeFactors, Fin (n.factorization r.val)
def base (j : Axis N) := j.1.val
def place (j : Axis N) := j.1.val ^ j.2.val
instance (j : Axis N) : NeZero (base N j) := ⟨(Nat.prime_of_mem_primeFactors j.1.property).ne_zero⟩

theorem all (j : Axis N) : place N j * base N j ∣ N := by
  rw [place, base, ← pow_succ]
  exact ((Nat.prime_of_mem_primeFactors j.1.property).pow_dvd_iff_le_factorization
    (NeZero.ne N)).mpr j.2.isLt

theorem prod (d : ℕ) (hd : d ∈ N.divisors) :
    ∏ j ∈ digits (base N) (place N) d, base N j = d := by
  have h := (Nat.mem_divisors.mp hd).1
  have hd0 := (Nat.pos_of_dvd_of_pos (Nat.mem_divisors.mp hd).1 (NeZero.pos N)).ne'
  have le := (Nat.factorization_le_iff_dvd hd0 (NeZero.ne N)).mpr h
  rw [digits, prod_filter, Fintype.prod_sigma]
  calc
    _ = ∏ r : N.primeFactors, r.val ^ d.factorization r.val := by
      apply prod_congr rfl
      intro r _
      have prime := Nat.prime_of_mem_primeFactors r.property
      simp only [base,place,← pow_succ, prime.pow_dvd_iff_le_factorization hd0,
        Nat.succ_le_iff]
      rw [Fin.prod_univ_eq_prod_range (fun i => if i < d.factorization r.val then r.val else 1),
        ← prod_filter, show (range (N.factorization r.val)).filter (· < d.factorization r.val) =
          range (d.factorization r.val) by ext i; simp; exact fun hi => lt_of_lt_of_le hi (le r.val)]
      simp
    _ = ∏ r ∈ N.primeFactors, r ^ d.factorization r :=
      (prod_subtype _ (fun _ => Iff.rfl) (fun r => r ^ d.factorization r)).symm
    _ = ∏ r ∈ d.primeFactors, r ^ d.factorization r := by
      symm
      apply prod_subset (Nat.primeFactors_mono h (NeZero.ne _))
      intro r hr hn
      have nd : ¬ r ∣ d := fun hr' => hn (Nat.mem_primeFactors.mpr
        ⟨Nat.prime_of_mem_primeFactors hr,hr',hd0⟩)
      simp [Nat.factorization_eq_zero_of_not_dvd nd]
    _ = d := by
      rw [prod_subtype _ (fun _ => Iff.rfl) (fun r => r ^ d.factorization r)]
      exact (Nat.prod_primeFactors_coe_pow_factorization hd0).symm

theorem separate (d : ℕ) (hd : d ∈ N.divisors) : Separates (base N) (place N) d := by
  apply separates_of_cover
  · exact fun j => (Nat.prime_of_mem_primeFactors j.1.property).one_lt
  · exact fun j => pow_pos (Nat.prime_of_mem_primeFactors j.1.property).pos _
  · rintro ⟨r,⟨i,hi⟩⟩
    cases i with
    | zero => left; exact pow_zero _
    | succ i => right; exact ⟨⟨r,⟨i,by omega⟩⟩,(pow_succ r.val i).symm⟩
  have hd0 := (Nat.pos_of_dvd_of_pos (Nat.mem_divisors.mp hd).1 (NeZero.pos N)).ne'
  have h := (Nat.mem_divisors.mp hd).1
  have le := (Nat.factorization_le_iff_dvd hd0 (NeZero.ne N)).mpr h
  let l := (digits (base N) (place N) d).lcm fun j => place N j * base N j
  have dl : l ∣ d := lcm_dvd fun _ hj => (mem_filter.mp hj).2
  have hl : l ≠ 0 := by intro hz; rw [hz,zero_dvd_iff] at dl; contradiction
  apply (Nat.factorization_le_iff_dvd hd0 hl).mp
  intro r
  by_cases hr : r ∈ d.primeFactors
  · have pr := Nat.prime_of_mem_primeFactors hr
    apply (pr.pow_dvd_iff_le_factorization hl).mp
    cases he : d.factorization r with
    | zero => simp
    | succ i =>
      let j : Axis N := ⟨⟨r,Nat.primeFactors_mono h (NeZero.ne _) hr⟩,⟨i,he.ge.trans (le r)⟩⟩
      have eq : place N j * base N j = r^(i+1) := (pow_succ _ _).symm
      rw [← eq]
      apply dvd_lcm
      exact mem_filter.mpr ⟨mem_univ _,eq.symm ▸ (pr.pow_dvd_iff_le_factorization hd0).mpr he.ge⟩
  · by_cases hp : r.Prime
    · have nd : ¬ r ∣ d := fun h => hr (Nat.mem_primeFactors.mpr ⟨hp,h,hd0⟩)
      simp [Nat.factorization_eq_zero_of_not_dvd nd]
    simp [Nat.factorization_eq_zero_of_not_prime _ hp]
end
end Canonical
